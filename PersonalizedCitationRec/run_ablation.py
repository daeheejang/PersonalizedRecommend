"""
run_ablation.py — 3-way Ablation Experiment

조건:
  1. Baseline     : P_u 없음, Ĉ<t 없음 (순수 CE)
  2. +P_u         : 저자 프로필 반영
  3. +P_u+Ĉ<t     : 저자 프로필 + 인용 누적 반영

지표: Recall@K, NDCG@K, MRR

실행:
  python run_ablation.py \
      --checkpoint checkpoints/best.pt \
      --eval-json data/eval_dataset.json \
      --candidates-jsonl data/candidates.jsonl \
      --profile-jsonl data/author_profiles.jsonl \
      --author-map data/author_map.json \
      --faiss-index data/candidates.index \
      --id-mapping data/id_mapping.pkl \
      --top-k 5 10 20 \
      --output-json results/ablation_results.json \
      --device cuda
"""

import argparse
import json
import math
import os
import pickle
import re
import sys
from typing import Dict, List, Optional, Set

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infer import PersonalizedCEInfer

CITE_PATTERN = re.compile(r'\[CITE:([\w_]+)\]')


# ── 지표 계산 ─────────────────────────────────────────────────────────────────

def recall_at_k(ranked: List[str], gold: Set[str], k: int) -> float:
    if not gold:
        return 0.0
    return sum(1 for p in ranked[:k] if p in gold) / len(gold)


def ndcg_at_k(ranked: List[str], gold: Set[str], k: int) -> float:
    dcg = sum(
        1.0 / math.log2(r + 2)
        for r, p in enumerate(ranked[:k]) if p in gold
    )
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / ideal if ideal > 0 else 0.0


def mrr(ranked: List[str], gold: Set[str]) -> float:
    for r, p in enumerate(ranked, 1):
        if p in gold:
            return 1.0 / r
    return 0.0


def compute_metrics(ranked: List[str], gold: Set[str], ks: List[int]) -> Dict:
    m = {}
    for k in ks:
        m[f"Recall@{k}"] = recall_at_k(ranked, gold, k)
        m[f"NDCG@{k}"]   = ndcg_at_k(ranked, gold, k)
    m["MRR"] = mrr(ranked, gold)
    return m


# ── 데이터 로더 ───────────────────────────────────────────────────────────────

def load_eval_dataset(path: str, max_eval: Optional[int] = None) -> List[Dict]:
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
    return data[:max_eval] if max_eval else data


def load_author_map(path: Optional[str]) -> Dict[str, str]:
    if not path or not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def extract_indoc_ids(full_text: str, candidates: Dict) -> List[str]:
    """full_text에서 [CITE:paper_id] 패턴으로 인용 논문 ID 추출 (candidates에 있는 것만)."""
    return [
        m.group(1)
        for m in CITE_PATTERN.finditer(full_text)
        if m.group(1) in candidates
    ]


# ── FAISS pre-filter ──────────────────────────────────────────────────────────

def load_faiss(index_path: str, id_mapping_path: str):
    try:
        import faiss
        index = faiss.read_index(index_path)
        with open(id_mapping_path, "rb") as f:
            id_mapping = pickle.load(f)
        print(f"[FAISS] {index.ntotal:,} vectors loaded")
        return index, id_mapping
    except Exception as e:
        print(f"[FAISS] 로드 실패 ({e}) → 전체 후보 사용")
        return None, None


def faiss_prefilter(query: str, faiss_index, id_mapping, specter, candidates: Dict, k: int) -> List[str]:
    q_vec = specter.encode([query[:512]])[0].reshape(1, -1).astype(np.float32)
    _, I = faiss_index.search(q_vec, k)
    return [id_mapping[i] for i in I[0] if i >= 0 and id_mapping.get(i) in candidates]


# ── 단일 조건 평가 ────────────────────────────────────────────────────────────

def run_condition(
    name: str,
    scorer: PersonalizedCEInfer,
    eval_data: List[Dict],
    author_map: Dict[str, str],
    ks: List[int],
    use_profile: bool,
    use_indoc: bool,
    faiss_index=None,
    id_mapping=None,
    prefilter_k: int = 1000,
) -> Dict:
    max_k = max(ks)
    agg: Dict[str, List[float]] = {f"Recall@{k}": [] for k in ks}
    for k in ks:
        agg[f"NDCG@{k}"] = []
    agg["MRR"] = []
    skipped = 0

    for item in tqdm(eval_data, desc=f"[{name}]"):
        source_pid = item.get("paper_id", "")
        query = (item.get("abstract") or item.get("title") or "").strip()[:512]
        if not query:
            skipped += 1
            continue

        # gold set
        refs = item.get("all_references") or []
        gold: Set[str] = set()
        for r in refs:
            pid = (r.get("paper_id") or r.get("paperId") or "") if isinstance(r, dict) else str(r)
            if pid and pid in scorer.candidates:
                gold.add(pid)
        if not gold:
            skipped += 1
            continue

        # 후보 목록
        if faiss_index is not None:
            cids = faiss_prefilter(query, faiss_index, id_mapping, scorer.specter, scorer.candidates, prefilter_k)
        else:
            cids = scorer.candidate_ids

        # 저자 ID
        author_id = author_map.get(source_pid) if use_profile else None

        # Ĉ<t
        indoc_ids = []
        if use_indoc:
            full_text = item.get("full_text") or ""
            indoc_ids = extract_indoc_ids(full_text, scorer.candidates)

        results = scorer.score(
            query=query,
            author_id=author_id,
            indoc_ids=indoc_ids,
            candidate_ids=cids,
            top_k=max_k,
        )
        ranked = [r["paper_id"] for r in results]
        m = compute_metrics(ranked, gold, ks)
        for key, val in m.items():
            agg[key].append(val)

    summary = {k: (sum(v) / len(v) if v else 0.0) for k, v in agg.items()}
    summary["n_evaluated"] = len(agg["MRR"])
    summary["n_skipped"]   = skipped
    return summary


# ── main ──────────────────────────────────────────────────────────────────────

def print_table(results: Dict[str, Dict], ks: List[int]):
    keys = [f"Recall@{k}" for k in ks] + [f"NDCG@{k}" for k in ks] + ["MRR"]
    header = f"{'Condition':<20}" + "".join(f"{k:>12}" for k in keys)
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for cond, metrics in results.items():
        row = f"{cond:<20}" + "".join(f"{metrics.get(k, 0):.4f}".rjust(12) for k in keys)
        print(row)
    print("=" * len(header))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",       required=True)
    parser.add_argument("--eval-json",        required=True)
    parser.add_argument("--candidates-jsonl", required=True)
    parser.add_argument("--profile-jsonl",    required=True)
    parser.add_argument("--author-map",       default=None)
    parser.add_argument("--faiss-index",      default=None)
    parser.add_argument("--id-mapping",       default=None)
    parser.add_argument("--prefilter-k",  type=int, default=1000)
    parser.add_argument("--top-k",        type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--batch-size",   type=int, default=128)
    parser.add_argument("--device",       default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-eval",     type=int, default=None)
    parser.add_argument("--output-json",  default="8.Experiment/results.json")
    args = parser.parse_args()

    # 모델 로드
    scorer = PersonalizedCEInfer(
        checkpoint       = args.checkpoint,
        candidates_jsonl = args.candidates_jsonl,
        profile_jsonl    = args.profile_jsonl,
        device           = args.device,
        batch_size       = args.batch_size,
    )

    # FAISS
    faiss_index, id_mapping = None, None
    if args.faiss_index and args.id_mapping:
        faiss_index, id_mapping = load_faiss(args.faiss_index, args.id_mapping)

    # 데이터
    print(f"[Ablation] eval_dataset 로드: {args.eval_json}")
    eval_data  = load_eval_dataset(args.eval_json, args.max_eval)
    author_map = load_author_map(args.author_map)
    print(f"[Ablation] 샘플={len(eval_data)}  author_map={len(author_map)}")

    # 3가지 조건 실행
    conditions = [
        ("Baseline",    False, False),
        ("+P_u",        True,  False),
        ("+P_u+Ĉ<t",   True,  True ),
    ]

    all_results = {}
    for name, use_profile, use_indoc in conditions:
        print(f"\n{'='*50}")
        print(f"조건: {name}  (profile={use_profile}  indoc={use_indoc})")
        print(f"{'='*50}")
        result = run_condition(
            name        = name,
            scorer      = scorer,
            eval_data   = eval_data,
            author_map  = author_map,
            ks          = args.top_k,
            use_profile = use_profile,
            use_indoc   = use_indoc,
            faiss_index = faiss_index,
            id_mapping  = id_mapping,
            prefilter_k = args.prefilter_k,
        )
        all_results[name] = result
        print(f"  n_evaluated={result['n_evaluated']}  n_skipped={result['n_skipped']}")

    # 결과 출력
    print_table(all_results, args.top_k)

    # 저장
    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n결과 저장: {args.output_json}")


if __name__ == "__main__":
    main()
