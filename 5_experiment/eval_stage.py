"""
eval_stage.py — 각 파이프라인 단계별 Recall/NDCG/MRR 평가

stage1/2/3 출력 jsonl을 받아서 메트릭을 계산한다.
stage를 자동 감지하므로 어떤 단계 파일이든 동일하게 사용 가능.

실행:
  python eval_stage.py --input results/step1_faiss.jsonl  --top-k 10 50 100 150
  python eval_stage.py --input results/step2_graph.jsonl  --top-k 10 50 100 150 300
  python eval_stage.py --input results/step3_top30.jsonl  --top-k 5 10 20 30
"""

import argparse
import json
import math
import os
from typing import Dict, List, Set


# ── 지표 ─────────────────────────────────────────────────────────────────────

def recall_at_k(ranked: List[str], gold: Set[str], k: int) -> float:
    if not gold:
        return 0.0
    return sum(1 for p in ranked[:k] if p in gold) / len(gold)


def ndcg_at_k(ranked: List[str], gold: Set[str], k: int) -> float:
    dcg   = sum(1.0 / math.log2(r + 2) for r, p in enumerate(ranked[:k]) if p in gold)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / ideal if ideal > 0 else 0.0


def mrr(ranked: List[str], gold: Set[str]) -> float:
    for r, p in enumerate(ranked, 1):
        if p in gold:
            return 1.0 / r
    return 0.0


# ── ranked list 추출 ──────────────────────────────────────────────────────────

def extract_ranked(item: Dict) -> List[str]:
    """stage 종류에 맞게 ranked paper_id 리스트 반환."""
    if "top30_pids" in item:          # stage3
        return item["top30_pids"]
    if "all_pids" in item:            # stage2
        return item["all_pids"]
    if "faiss_hits" in item:          # stage1
        return [h[0] for h in item["faiss_hits"]]
    return []


def detect_stage(item: Dict) -> str:
    if "top30_pids" in item:
        return "Stage 3 (top-30)"
    if "all_pids" in item:
        return "Stage 2 (graph-expanded)"
    if "faiss_hits" in item:
        return "Stage 1 (FAISS)"
    return "Unknown"


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",    required=True, help="step1/2/3 jsonl 경로")
    parser.add_argument("--top-k",    type=int, nargs="+", default=[5, 10, 20, 30])
    parser.add_argument("--output",   default=None, help="결과 JSON 저장 경로 (선택)")
    parser.add_argument("--max-eval", type=int, default=None, help="평가 쿼리 수 제한")
    args = parser.parse_args()

    # ── 로드 ─────────────────────────────────────────────────────────────────
    data = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    if args.max_eval:
        data = data[:args.max_eval]

    if not data:
        print("데이터 없음.")
        return

    stage = detect_stage(data[0])
    print(f"\n{'='*55}")
    print(f"  {stage} 평가")
    print(f"  파일 : {args.input}")
    print(f"  쿼리 : {len(data):,}개  /  Top-K: {sorted(args.top_k)}")
    print(f"{'='*55}")

    ks = sorted(args.top_k)
    agg: Dict[str, List[float]] = {}
    for k in ks:
        agg[f"Recall@{k}"] = []
        agg[f"NDCG@{k}"]   = []
    agg["MRR"] = []

    skipped    = 0
    gold_sizes = []

    for item in data:
        gold_set = set(item.get("gold", []))
        ranked   = extract_ranked(item)

        if not gold_set or not ranked:
            skipped += 1
            continue

        gold_sizes.append(len(gold_set))
        for k in ks:
            agg[f"Recall@{k}"].append(recall_at_k(ranked, gold_set, k))
            agg[f"NDCG@{k}"].append(ndcg_at_k(ranked, gold_set, k))
        agg["MRR"].append(mrr(ranked, gold_set))

    n = len(agg["MRR"])
    summary = {k: (sum(v) / len(v) if v else 0.0) for k, v in agg.items()}
    summary["n_evaluated"]  = n
    summary["n_skipped"]    = skipped
    summary["avg_gold_size"] = sum(gold_sizes) / len(gold_sizes) if gold_sizes else 0.0

    # ── 출력 ─────────────────────────────────────────────────────────────────
    w = 28
    print(f"\n  {'Metric':<15}  {'Value':>10}")
    print(f"  {'-'*w}")
    for k in ks:
        print(f"  {'Recall@'+str(k):<15}  {summary[f'Recall@{k}']:>10.4f}")
    print()
    for k in ks:
        print(f"  {'NDCG@'+str(k):<15}  {summary[f'NDCG@{k}']:>10.4f}")
    print()
    print(f"  {'MRR':<15}  {summary['MRR']:>10.4f}")
    print(f"  {'-'*w}")
    print(f"  {'n_evaluated':<15}  {n:>10,}")
    print(f"  {'n_skipped':<15}  {skipped:>10,}")
    print(f"  {'avg_gold_size':<15}  {summary['avg_gold_size']:>10.2f}")
    print(f"{'='*55}\n")

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"결과 저장 → {args.output}")


if __name__ == "__main__":
    main()
