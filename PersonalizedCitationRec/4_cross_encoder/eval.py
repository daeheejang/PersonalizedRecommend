"""
eval.py — Recall@K / MRR / NDCG@K 평가

eval_dataset.json 내 각 논문에 대해:
  - 후보 풀(candidates.jsonl)에서 Cross-Encoder로 스코어링
  - ground truth: all_references 중 candidates에 존재하는 논문
  - Recall@K, MRR, NDCG@K 계산

실행:
  python eval.py \
      --checkpoint 7.Scorer/checkpoints/best.pt \
      --eval-json archive3/eval_dataset.json \
      --candidates-jsonl archive3/candidates.jsonl \
      --profile-jsonl 6.AuthorProfile/author_profiles.jsonl \
      --author-map 6.AuthorProfile/author_map.json \
      --top-k 10 20 50 \
      --device cuda \
      --max-eval 500
"""

import argparse
import json
import math
import os
import pickle
from typing import Dict, List, Optional, Set

import numpy as np
import torch
from tqdm import tqdm

from infer import PersonalizedCEInfer


# ── 지표 계산 ─────────────────────────────────────────────────────────────────

def recall_at_k(ranked_ids: List[str], gold: Set[str], k: int) -> float:
    if not gold:
        return 0.0
    hits = sum(1 for pid in ranked_ids[:k] if pid in gold)
    return hits / len(gold)


def mrr(ranked_ids: List[str], gold: Set[str]) -> float:
    for rank, pid in enumerate(ranked_ids, 1):
        if pid in gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids: List[str], gold: Set[str], k: int) -> float:
    dcg = 0.0
    for rank, pid in enumerate(ranked_ids[:k], 1):
        if pid in gold:
            dcg += 1.0 / math.log2(rank + 1)
    # ideal DCG
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / ideal if ideal > 0 else 0.0


# ── eval_dataset 로더 ─────────────────────────────────────────────────────────

def load_eval_dataset(path: str, max_eval: Optional[int] = None) -> List[Dict]:
    """
    eval_dataset.json 로드.
    형식: list of {paper_id, title, abstract, full_text, all_references, n_cite_mapped}
    또는 jsonl 형식도 지원.
    """
    ext = os.path.splitext(path)[1].lower()

    if ext == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = list(data.values())
    else:  # jsonl
        data = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))

    if max_eval:
        data = data[:max_eval]
    return data


def load_author_map(path: Optional[str]) -> Dict[str, str]:
    """paper_id → author_id 매핑 (없으면 빈 dict)."""
    if not path or not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ── 메인 평가 루프 ────────────────────────────────────────────────────────────

def evaluate(
    scorer: PersonalizedCEInfer,
    eval_data: List[Dict],
    author_map: Dict[str, str],
    ks: List[int],
    candidate_ids: Optional[List[str]] = None,   # None이면 item["_candidate_ids"] 사용
) -> Dict:
    max_k = max(ks)
    metrics = {f"Recall@{k}": [] for k in ks}
    metrics["MRR"] = []
    for k in ks:
        metrics[f"NDCG@{k}"] = []

    skipped = 0

    for item in tqdm(eval_data, desc="Evaluating"):
        source_pid = item.get("paper_id", "")
        # 쿼리: abstract (없으면 title)
        query = (item.get("abstract") or item.get("title") or "").strip()[:512]
        if not query:
            skipped += 1
            continue

        # ground truth: all_references 중 candidates에 있는 것
        refs = item.get("all_references") or []
        gold: Set[str] = set()
        for r in refs:
            if isinstance(r, dict):
                pid = r.get("paper_id") or r.get("paperId") or ""
            else:
                pid = str(r)
            if pid and pid in scorer.candidates:
                gold.add(pid)

        if not gold:
            skipped += 1
            continue

        # 저자 ID
        author_id = author_map.get(source_pid)

        # Ĉ<t: eval_dataset에 indoc_citations 있으면 사용
        indoc_ids = item.get("indoc_citations") or item.get("indoc_paper_ids") or []

        # 스코어링 (item별 pre-filter 후보 우선 사용)
        cids = item.get("_candidate_ids") or candidate_ids or scorer.candidate_ids
        results = scorer.score(
            query=query,
            author_id=author_id,
            indoc_ids=indoc_ids,
            candidate_ids=cids,
            top_k=max_k,
        )
        ranked_ids = [r["paper_id"] for r in results]

        # 지표 계산
        for k in ks:
            metrics[f"Recall@{k}"].append(recall_at_k(ranked_ids, gold, k))
            metrics[f"NDCG@{k}"].append(ndcg_at_k(ranked_ids, gold, k))
        metrics["MRR"].append(mrr(ranked_ids, gold))

    # 평균
    summary = {}
    for key, vals in metrics.items():
        summary[key] = sum(vals) / len(vals) if vals else 0.0

    summary["n_evaluated"] = sum(len(v) for v in [metrics["MRR"]])
    summary["n_skipped"]   = skipped
    return summary


# ── main ──────────────────────────────────────────────────────────────────────

def load_faiss_index(index_path: str, id_mapping_path: str):
    """
    archive3/candidates.index + id_mapping.pkl 로드.
    FAISS로 빠른 pre-filter 후 CE re-rank.
    """
    try:
        import faiss
        index = faiss.read_index(index_path)
        with open(id_mapping_path, "rb") as f:
            id_mapping = pickle.load(f)   # int → paper_id
        print(f"[FAISS] index loaded: {index.ntotal:,} vectors")
        return index, id_mapping
    except Exception as e:
        print(f"[FAISS] 로드 실패 ({e}) → 전체 후보 사용")
        return None, None


def get_query_embedding(query: str, specter) -> np.ndarray:
    """쿼리 텍스트 → SPECTER2 임베딩."""
    return specter.encode([query[:512]])[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",       required=True)
    parser.add_argument("--eval-json",        required=True,
                        help="archive3/eval_dataset.json")
    parser.add_argument("--candidates-jsonl", required=True)
    parser.add_argument("--profile-jsonl",    required=True)
    parser.add_argument("--author-map",       default=None,
                        help="paper_id→author_id JSON (없어도 됨)")
    parser.add_argument("--faiss-index",      default=None,
                        help="archive3/candidates.index (pre-filter용)")
    parser.add_argument("--id-mapping",       default=None,
                        help="archive3/id_mapping.pkl")
    parser.add_argument("--prefilter-k",  type=int, default=1000,
                        help="FAISS로 pre-filter할 후보 수")
    parser.add_argument("--top-k", type=int, nargs="+", default=[10, 20, 50])
    parser.add_argument("--batch-size",  type=int, default=128)
    parser.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-eval",    type=int, default=None,
                        help="평가할 최대 샘플 수 (빠른 테스트용)")
    parser.add_argument("--output-json", default=None,
                        help="결과 저장 경로 (optional)")
    args = parser.parse_args()

    # 모델 로드
    scorer = PersonalizedCEInfer(
        checkpoint       = args.checkpoint,
        candidates_jsonl = args.candidates_jsonl,
        profile_jsonl    = args.profile_jsonl,
        device           = args.device,
        batch_size       = args.batch_size,
    )

    # FAISS 인덱스 로드 (있으면)
    faiss_index, id_mapping = None, None
    if args.faiss_index and args.id_mapping:
        faiss_index, id_mapping = load_faiss_index(args.faiss_index, args.id_mapping)

    # 데이터 로드
    print(f"[Eval] eval_dataset 로드 중: {args.eval_json}")
    eval_data  = load_eval_dataset(args.eval_json, args.max_eval)
    author_map = load_author_map(args.author_map)
    print(f"[Eval] 샘플 수: {len(eval_data)}  author_map: {len(author_map)}")

    # 평가: FAISS pre-filter → CE re-rank
    if faiss_index is not None:
        print(f"[Eval] FAISS pre-filter({args.prefilter_k}) → CE re-rank 모드")
        for item in eval_data:
            query = (item.get("abstract") or item.get("title") or "").strip()
            if query:
                q_vec = get_query_embedding(query, scorer.specter)
                q_vec = q_vec.reshape(1, -1).astype(np.float32)
                _, I = faiss_index.search(q_vec, args.prefilter_k)
                item["_candidate_ids"] = [
                    id_mapping[int(i)] for i in I[0]
                    if i >= 0 and id_mapping.get(int(i)) in scorer.candidates
                ]
    else:
        print("[Eval] 전체 후보 스코어링 모드 (느림)")

    summary = evaluate(
        scorer       = scorer,
        eval_data    = eval_data,
        author_map   = author_map,
        ks           = args.top_k,
        candidate_ids= None,   # evaluate 내부에서 item별로 처리
    )

    # 출력
    print("\n=== 평가 결과 ===")
    for key, val in summary.items():
        if isinstance(val, float):
            print(f"  {key}: {val:.4f}")
        else:
            print(f"  {key}: {val}")

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"\n결과 저장: {args.output_json}")


if __name__ == "__main__":
    main()
