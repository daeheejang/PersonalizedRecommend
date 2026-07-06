"""
stage4_ce_ablation.py — CE Re-rank Ablation (3 조건)

입력: step3_top30.jsonl, 학습된 CE 체크포인트, author_profiles, author_map
출력: step4_results.jsonl
  {paper_id, gold, "Baseline": [...], "+P_u": [...], "+P_u+Ĉ<t": [...]}

메트릭 (각 조건별 상세 출력):
  - Recall@5/10/20
  - NDCG@5/10/20
  - MRR
  - gate값 (P_u 반영도)
  - author_map 히트율 (몇 %가 저자 프로필 있는지)
  - Ĉ<t 평균 길이

실행:
  python 8.Experiment/stage4_ce_ablation.py \
      --input 8.Experiment/results/step3_top30.jsonl \
      --eval-json archive3/eval_dataset.json \
      --checkpoint 7.Scorer/checkpoints/best.pt \
      --candidates-jsonl archive3/candidates.jsonl \
      --profile-jsonl 6.AuthorProfile/author_profiles.jsonl \
      --author-map 6.AuthorProfile/author_map.json \
      --output 8.Experiment/results/step4_results.jsonl \
      --top-k 5 10 20 \
      --device cuda
"""

import argparse
import json
import math
import os
import re
import sys
from typing import Dict, List, Optional, Set

import torch
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "7.Scorer"))
from infer import PersonalizedCEInfer

CITE_PATTERN = re.compile(r'\[CITE:([\w_]+)\]')


# ── 지표 계산 ─────────────────────────────────────────────────────────────────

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


def compute_all_metrics(ranked: List[str], gold: Set[str], ks: List[int]) -> Dict:
    m = {}
    for k in ks:
        m[f"Recall@{k}"] = recall_at_k(ranked, gold, k)
        m[f"NDCG@{k}"]   = ndcg_at_k(ranked, gold, k)
    m["MRR"] = mrr(ranked, gold)
    return m


# ── eval_dataset (Ĉ<t 추출용) ─────────────────────────────────────────────────

def load_eval_dataset(path: str) -> Dict[str, Dict]:
    """paper_id → item"""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return {item["paper_id"]: item for item in data}
        return data
    result = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line.strip())
            result[item["paper_id"]] = item
    return result


def load_author_map(path: Optional[str]) -> Dict[str, str]:
    if not path or not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def extract_indoc_ids(full_text: str, candidates: Dict) -> List[str]:
    return [m.group(1) for m in CITE_PATTERN.finditer(full_text)
            if m.group(1) in candidates]


# ── 단일 조건 평가 ────────────────────────────────────────────────────────────

def run_condition(
    name: str,
    scorer: PersonalizedCEInfer,
    step3_data: List[Dict],
    eval_map: Dict[str, Dict],
    author_map: Dict[str, str],
    ks: List[int],
    use_profile: bool,
    use_indoc: bool,
) -> Dict:
    max_k = max(ks)
    agg = {f"Recall@{k}": [] for k in ks}
    for k in ks:
        agg[f"NDCG@{k}"] = []
    agg["MRR"] = []

    author_hit   = 0   # 저자 프로필 있는 쿼리 수
    indoc_lengths = [] # Ĉ<t 길이
    skipped = 0

    for item in tqdm(step3_data, desc=f"  [{name}]"):
        source_pid  = item["paper_id"]
        top30_pids  = item["top30_pids"]
        gold_set    = set(item["gold"])

        if not top30_pids or not gold_set:
            skipped += 1
            continue

        # 저자 ID
        author_id = author_map.get(source_pid) if use_profile else None
        if author_id:
            author_hit += 1

        # Ĉ<t
        indoc_ids = []
        if use_indoc:
            eval_item = eval_map.get(source_pid, {})
            full_text = eval_item.get("full_text") or ""
            indoc_ids = extract_indoc_ids(full_text, scorer.candidates)
            indoc_lengths.append(len(indoc_ids))

        results = scorer.score(
            query=item["query"],
            author_id=author_id,
            indoc_ids=indoc_ids,
            candidate_ids=top30_pids,
            top_k=max_k,
        )
        ranked = [r["paper_id"] for r in results]
        m = compute_all_metrics(ranked, gold_set, ks)
        for key, val in m.items():
            agg[key].append(val)

    n = len(agg["MRR"])
    summary = {k: (sum(v) / len(v) if v else 0.0) for k, v in agg.items()}
    summary["n_evaluated"]    = n
    summary["n_skipped"]      = skipped
    summary["author_hit_rate"]= author_hit / n if n > 0 else 0.0
    summary["avg_indoc_len"]  = float(sum(indoc_lengths) / len(indoc_lengths)) \
                                if indoc_lengths else 0.0
    return summary


# ── 출력 테이블 ───────────────────────────────────────────────────────────────

def print_condition_detail(name: str, result: Dict, ks: List[int]):
    print(f"\n  ── {name} ──────────────────────────────────────")
    for k in ks:
        print(f"    Recall@{k:<3}  : {result[f'Recall@{k}']:.4f}")
    print()
    for k in ks:
        print(f"    NDCG@{k:<3}    : {result[f'NDCG@{k}']:.4f}")
    print()
    print(f"    MRR          : {result['MRR']:.4f}")
    print(f"    n_evaluated  : {result['n_evaluated']:,}")
    print(f"    n_skipped    : {result['n_skipped']:,}")
    if result["author_hit_rate"] > 0:
        print(f"    author 히트율 : {result['author_hit_rate']:.2%}")
    if result["avg_indoc_len"] > 0:
        print(f"    평균 Ĉ<t 길이 : {result['avg_indoc_len']:.1f}")


def print_comparison_table(results: Dict[str, Dict], ks: List[int]):
    keys = [f"Recall@{k}" for k in ks] + [f"NDCG@{k}" for k in ks] + ["MRR"]
    header = f"  {'Condition':<18}" + "".join(f"{k:>12}" for k in keys)
    sep = "="*len(header)
    print(f"\n{sep}")
    print("  비교 테이블")
    print(sep)
    print(header)
    print("-"*len(header))
    baseline = results.get("Baseline", {})
    for cond, metrics in results.items():
        row = f"  {cond:<18}" + "".join(f"{metrics.get(k,0):.4f}".rjust(12) for k in keys)
        print(row)
    print("-"*len(header))
    # Delta 행 (+P_u vs Baseline, +P_u+Ĉ<t vs Baseline)
    for cond in ["+P_u", "+P_u+Ĉ<t"]:
        if cond in results and baseline:
            deltas = [results[cond].get(k, 0) - baseline.get(k, 0) for k in keys]
            row = f"  {f'Δ{cond}':<18}" + "".join(f"{d:>+12.4f}" for d in deltas)
            print(row)
    print(sep)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",            required=True,  help="step3_top30.jsonl")
    parser.add_argument("--eval-json",        required=True,  help="Ĉ<t 추출용")
    parser.add_argument("--checkpoint",       required=True)
    parser.add_argument("--candidates-jsonl", required=True)
    parser.add_argument("--profile-jsonl",    required=True)
    parser.add_argument("--author-map",       default=None)
    parser.add_argument("--output",           default="8.Experiment/results/step4_results.jsonl")
    parser.add_argument("--top-k",   type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device",   default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-eval", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    print("[1/3] 모델 / 데이터 로드 중 …")
    scorer = PersonalizedCEInfer(
        checkpoint       = args.checkpoint,
        candidates_jsonl = args.candidates_jsonl,
        profile_jsonl    = args.profile_jsonl,
        device           = args.device,
        batch_size       = args.batch_size,
    )
    print(f"  gate 초기값: {scorer.model.gate.item():.4f}")

    eval_map   = load_eval_dataset(args.eval_json)
    author_map = load_author_map(args.author_map)
    print(f"  eval_map={len(eval_map):,}  author_map={len(author_map):,}")

    print("[2/3] step3 데이터 로드 중 …")
    step3_data = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            step3_data.append(json.loads(line.strip()))
    if args.max_eval:
        step3_data = step3_data[:args.max_eval]
    print(f"  쿼리 수: {len(step3_data):,}")

    print("\n[3/3] 3-way Ablation CE Re-rank")
    print("="*55)
    print(f"  gate값: {scorer.model.gate.item():.6f}  (tanh={torch.tanh(scorer.model.gate).item():.6f})")
    print("="*55)

    conditions = [
        ("Baseline",  False, False),
        ("+P_u",      True,  False),
        ("+P_u+Ĉ<t",  True,  True),
    ]

    all_results = {}
    result_records = []  # step4_results.jsonl 저장용 (조건별 ranked list)

    for name, use_profile, use_indoc in conditions:
        print(f"\n{'='*55}")
        print(f"  조건: {name}  (profile={use_profile}  indoc={use_indoc})")
        result = run_condition(
            name, scorer, step3_data, eval_map, author_map,
            args.top_k, use_profile, use_indoc,
        )
        all_results[name] = result
        print_condition_detail(name, result, args.top_k)

    # 비교 테이블
    print_comparison_table(all_results, args.top_k)

    # 저장
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n결과 저장 → {args.output}")


if __name__ == "__main__":
    main()
