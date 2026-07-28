"""
stage1_retrieve.py — Context-aware FAISS 검색 (context 단위, top-150)

전체 contexts를 먼저 수집 → 한 번에 배치 SPECTER2 인코딩 → 배치 FAISS 검색
논문마다 따로 호출하는 대신 전체를 한 번에 처리해 속도를 대폭 개선.

입력: eval_dataset.json, candidates.index, id_mapping.pkl, embedding_db.pkl
출력: step1_faiss.jsonl
  {
    "paper_id":   "arxiv_xxx",       # source paper (author_map 조회용)
    "query_id":   "arxiv_xxx__3",    # context 고유 ID
    "query":      "citation context text",
    "gold":       ["cited_paper_id"],
    "faiss_hits": [["pid", score], ...]
  }

실행:
  python 5_experiment/stage1_retrieve.py \
      --eval-json        data/eval_dataset.json \
      --candidates-jsonl data/candidates.jsonl \
      --faiss-index      data/candidates.index \
      --id-mapping       data/id_mapping.pkl \
      --embedding-db     data/embedding_db.pkl \
      --output           results/step1_faiss.jsonl \
      --n-faiss          150 \
      --context-window   300
"""

import argparse
import json
import os
import pickle
import re
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "4_cross_encoder"))
from dataset import SPECTER2Encoder

CITE_PATTERN = re.compile(r'\[CITE:([\w_]+)\]')


# ── Citation context 추출 ─────────────────────────────────────────────────────

def extract_citation_contexts(
    full_text: str,
    candidates: set,
    window: int = 300,
) -> List[Tuple[str, str]]:
    """
    full_text에서 [CITE:xxx] 마커를 찾아 주변 window 문자를 context로 추출.
    Returns: List of (cited_paper_id, context_text)
    """
    results = []
    for m in CITE_PATTERN.finditer(full_text):
        cited_id = m.group(1)
        if cited_id not in candidates:
            continue
        start = max(0, m.start() - window)
        end   = min(len(full_text), m.end() + window)
        ctx   = full_text[start:end]
        ctx   = CITE_PATTERN.sub('', ctx).strip()
        ctx   = ' '.join(ctx.split())[:512]
        if ctx:
            results.append((cited_id, ctx))
    return results


# ── 데이터 로드 ───────────────────────────────────────────────────────────────

def load_eval_dataset(path: str, max_n: Optional[int] = None) -> List[Dict]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = list(data.values())
    else:
        data = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
    return data[:max_n] if max_n else data


def load_candidates(path: str) -> set:
    pids = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line.strip())
            pid = obj.get("paper_id")
            if pid:
                pids.add(pid)
    return pids


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json",        required=True)
    parser.add_argument("--candidates-jsonl", required=True)
    parser.add_argument("--faiss-index",      required=True)
    parser.add_argument("--id-mapping",       required=True)
    parser.add_argument("--embedding-db",     required=True)
    parser.add_argument("--output",           default="results/step1_faiss.jsonl")
    parser.add_argument("--n-faiss",        type=int, default=150)
    parser.add_argument("--context-window", type=int, default=300)
    parser.add_argument("--encode-batch",   type=int, default=256,
                        help="SPECTER2 배치 크기 (default: 256)")
    parser.add_argument("--max-eval",       type=int, default=None)
    parser.add_argument("--device",         default="cuda")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    # ── Step 1: 데이터 로드 ───────────────────────────────────────────────────
    print("[1/4] 데이터 로드 중 ...")
    eval_data  = load_eval_dataset(args.eval_json, args.max_eval)
    candidates = load_candidates(args.candidates_jsonl)
    print(f"  eval_data: {len(eval_data):,}  candidates: {len(candidates):,}")

    import faiss
    faiss_index = faiss.read_index(args.faiss_index)
    with open(args.id_mapping, "rb") as f:
        id_mapping: Dict[int, str] = pickle.load(f)
    print(f"  FAISS: {faiss_index.ntotal:,} vectors")

    print("[2/4] Embedding DB 로드 중 ...")
    with open(args.embedding_db, "rb") as f:
        embedding_db: Dict[str, np.ndarray] = pickle.load(f)
    print(f"  embedding_db: {len(embedding_db):,}")

    # ── Step 2: 전체 contexts 수집 ───────────────────────────────────────────
    print(f"[3/4] Citation contexts 수집 중 ... (window={args.context_window})")
    records_meta: List[Tuple[str, str, str, str]] = []
    # (source_pid, query_id, cited_id, ctx_text)

    n_skipped = 0
    for item in tqdm(eval_data, desc="  contexts 추출"):
        source_pid = item.get("paper_id", "")
        full_text  = item.get("full_text") or ""
        ctx_pairs  = extract_citation_contexts(full_text, candidates, args.context_window)

        if not ctx_pairs:
            n_skipped += 1
            continue

        for ctx_idx, (cited_id, ctx_text) in enumerate(ctx_pairs):
            query_id = f"{source_pid}__{ctx_idx}"
            records_meta.append((source_pid, query_id, cited_id, ctx_text))

    n_contexts = len(records_meta)
    print(f"  총 contexts: {n_contexts:,}  (skipped papers: {n_skipped:,})")

    # ── Step 3: 배치 SPECTER2 인코딩 ─────────────────────────────────────────
    print(f"[4/4] 배치 SPECTER2 인코딩 + FAISS 검색 중 ... (batch={args.encode_batch})")
    specter = SPECTER2Encoder(device=args.device)

    with open(args.output, "w", encoding="utf-8") as out_f:
        for batch_start in tqdm(range(0, n_contexts, args.encode_batch), desc="  배치 처리"):
            batch = records_meta[batch_start : batch_start + args.encode_batch]
            texts = [meta[3] for meta in batch]  # ctx_text

            # SPECTER2 배치 인코딩
            vecs = specter.encode(texts)  # (B, 768)
            vecs_f32 = vecs.astype(np.float32)

            # FAISS 배치 검색
            D, I = faiss_index.search(vecs_f32, args.n_faiss * 2)  # (B, n_faiss*2)

            for (source_pid, query_id, cited_id, ctx_text), distances, indices in zip(batch, D, I):
                hits = []
                for score, idx in zip(distances, indices):
                    if idx < 0:
                        continue
                    pid = id_mapping.get(int(idx))
                    if pid and pid in candidates:
                        hits.append([pid, float(score)])
                    if len(hits) >= args.n_faiss:
                        break

                record = {
                    "paper_id":   source_pid,
                    "query_id":   query_id,
                    "query":      ctx_text,
                    "gold":       [cited_id],
                    "faiss_hits": hits,
                }
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\n[완료] {n_contexts:,}개 contexts 저장 → {args.output}")
    print(f"  eval_stage.py 예: python eval_stage.py --input {args.output} --top-k 1 5 10 50 150")


if __name__ == "__main__":
    main()
