"""
stage1_retrieve.py — FAISS 검색 (top-150)

입력: eval_dataset.json, candidates.index, id_mapping.pkl, embedding_db.pkl
출력: step1_faiss.jsonl
  {"paper_id": "...", "query": "...", "gold": [...], "faiss_hits": [["pid", score], ...]}

실행:
  python 5_experiment/stage1_retrieve.py \
      --eval-json data/eval_dataset.json \
      --candidates-jsonl data/candidates.jsonl \
      --faiss-index data/candidates.index \
      --id-mapping data/id_mapping.pkl \
      --embedding-db data/embedding_db.pkl \
      --output results/step1_faiss.jsonl \
      --n-faiss 150
"""

import argparse, json, os, pickle, sys
from typing import Dict, List, Optional

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "4_cross_encoder"))
from dataset import SPECTER2Encoder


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


def load_candidates(path: str) -> Dict[str, Dict]:
    cands = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line.strip())
            pid = obj.get("paper_id")
            if pid:
                cands[pid] = obj
    return cands


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json",        required=True)
    parser.add_argument("--candidates-jsonl", required=True)
    parser.add_argument("--faiss-index",      required=True)
    parser.add_argument("--id-mapping",       required=True)
    parser.add_argument("--embedding-db",     required=True)
    parser.add_argument("--output",           default="results/step1_faiss.jsonl")
    parser.add_argument("--n-faiss",  type=int, default=150)
    parser.add_argument("--max-eval", type=int, default=None)
    parser.add_argument("--device",   default="cuda")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    print("[1/4] 데이터 로드 중 ...")
    eval_data  = load_eval_dataset(args.eval_json, args.max_eval)
    candidates = load_candidates(args.candidates_jsonl)

    import faiss
    faiss_index = faiss.read_index(args.faiss_index)
    with open(args.id_mapping, "rb") as f:
        id_mapping: Dict[int, str] = pickle.load(f)
    print(f"  FAISS: {faiss_index.ntotal:,} vectors")

    print("[2/4] Embedding DB 로드 중 ...")
    with open(args.embedding_db, "rb") as f:
        embedding_db: Dict[str, np.ndarray] = pickle.load(f)
    print(f"  embedding_db: {len(embedding_db):,}")

    print("[3/4] SPECTER2 로드 중 ...")
    specter = SPECTER2Encoder(device=args.device)

    print("[4/4] FAISS 검색 중 ...")
    skipped = 0
    with open(args.output, "w", encoding="utf-8") as out_f:
        for item in tqdm(eval_data):
            source_pid = item.get("paper_id", "")
            query = (item.get("abstract") or item.get("title") or "").strip()[:512]
            if not query:
                skipped += 1
                continue

            refs = item.get("all_references") or []
            gold = []
            for r in refs:
                pid = (r.get("paper_id") or r.get("paperId") or "") if isinstance(r, dict) else str(r)
                if pid and pid in candidates:
                    gold.append(pid)
            if not gold:
                skipped += 1
                continue

            q_vec = specter.encode([query])[0].reshape(1, -1).astype(np.float32)
            D, I = faiss_index.search(q_vec, args.n_faiss * 2)
            hits = []
            for score, idx in zip(D[0], I[0]):
                if idx < 0:
                    continue
                pid = id_mapping.get(int(idx))
                if pid and pid in candidates:
                    hits.append([pid, float(score)])
                if len(hits) >= args.n_faiss:
                    break

            record = {"paper_id": source_pid, "query": query, "gold": gold, "faiss_hits": hits}
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    total = len(eval_data) - skipped
    print(f"\n[완료] {total:,}개 저장 -> {args.output}  (skipped={skipped})")


if __name__ == "__main__":
    main()
