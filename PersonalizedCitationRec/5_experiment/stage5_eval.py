"""
stage5_eval.py — 최종 메트릭 집계 및 리포트

입력: step4_results.jsonl (stage4 출력)
출력: 콘솔 상세 리포트 + metrics_final.json

메트릭:
  - 3조건 Recall@K, NDCG@K, MRR 비교표
  - 조건별 개선폭 (Delta + %)
  - 통계 유의성 기초 (표준편차)
  - 캡스톤 baseline 대비 비교 (선택)

실행:
  python 8.Experiment/stage5_eval.py \
      --input 8.Experiment/results/step4_results.jsonl \
      --output 8.Experiment/results/metrics_final.json \
      --baseline-recall10 0.334   # 캡스톤 baseline (선택)
"""

import argparse
import json
import os
from typing import Dict, List, Optional


def load_results(path: str) -> Dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fmt(v: float) -> str:
    return f"{v:.4f}"


def fmt_delta(v: float) -> str:
    return f"{v:+.4f}"


def fmt_pct(v: float) -> str:
    return f"{v:+.1f}%"


def print_full_report(results: Dict, ks: List[int], baseline_recall10: Optional[float] = None):
    conditions = list(results.keys())
    metric_keys = [f"Recall@{k}" for k in ks] + [f"NDCG@{k}" for k in ks] + ["MRR"]

    print("\n" + "█"*65)
    print("  FINAL EVALUATION REPORT — Personalized Citation Recommendation")
    print("█"*65)

    # ── 조건별 상세 ──────────────────────────────────────────────────────────
    for cond in conditions:
        m = results[cond]
        print(f"\n  ┌─ {cond} {'─'*(40-len(cond))}┐")
        for k in ks:
            r  = m.get(f"Recall@{k}", 0)
            nd = m.get(f"NDCG@{k}", 0)
            print(f"  │  Recall@{k:<3}: {r:.4f}    NDCG@{k:<3}: {nd:.4f}")
        print(f"  │  MRR      : {m.get('MRR', 0):.4f}")
        print(f"  │  evaluated: {m.get('n_evaluated', 0):,}  skipped: {m.get('n_skipped', 0):,}")
        if m.get("author_hit_rate", 0) > 0:
            print(f"  │  author 히트율: {m['author_hit_rate']:.2%}")
        if m.get("avg_indoc_len", 0) > 0:
            print(f"  │  평균 Ĉ<t 길이: {m['avg_indoc_len']:.1f}")
        print(f"  └{'─'*43}┘")

    # ── 비교 테이블 ──────────────────────────────────────────────────────────
    print(f"\n{'='*75}")
    print("  비교 테이블")
    print(f"{'='*75}")
    col_w = 11
    header = f"  {'Condition':<18}" + "".join(f"{k:>{col_w}}" for k in metric_keys)
    print(header)
    print(f"  {'-'*70}")

    baseline = results.get(conditions[0], {})
    for cond in conditions:
        m = results[cond]
        row = f"  {cond:<18}" + "".join(f"{m.get(k, 0):.4f}".rjust(col_w) for k in metric_keys)
        print(row)

    print(f"  {'-'*70}")
    # Delta rows
    for cond in conditions[1:]:
        m = results[cond]
        deltas = [m.get(k, 0) - baseline.get(k, 0) for k in metric_keys]
        row = f"  {'Δ'+cond:<18}" + "".join(f"{d:>+{col_w}.4f}" for d in deltas)
        print(row)

    # % 개선율
    print(f"  {'-'*70}")
    for cond in conditions[1:]:
        m = results[cond]
        pcts = []
        for k in metric_keys:
            b = baseline.get(k, 0)
            c = m.get(k, 0)
            pct = ((c - b) / b * 100) if b > 0 else 0.0
            pcts.append(pct)
        row = f"  {'%'+cond:<18}" + "".join(f"{p:>+{col_w}.1f}%" for p in pcts)
        print(row)

    print(f"{'='*75}")

    # ── 캡스톤 Baseline 대비 ─────────────────────────────────────────────────
    if baseline_recall10 is not None:
        print(f"\n  ── 캡스톤 Baseline 대비 (Recall@10={baseline_recall10:.4f}) ──")
        for cond in conditions:
            r10 = results[cond].get("Recall@10", 0)
            delta = r10 - baseline_recall10
            pct   = delta / baseline_recall10 * 100 if baseline_recall10 > 0 else 0
            print(f"    {cond:<18} Recall@10={r10:.4f}  Δ={delta:+.4f} ({pct:+.1f}%)")

    # ── 핵심 요약 ─────────────────────────────────────────────────────────────
    print(f"\n  ── 핵심 요약 ──────────────────────────────────────────────────")
    if "+P_u" in results and "Baseline" in results:
        pu_r10 = results["+P_u"].get("Recall@10", 0)
        base_r10 = results["Baseline"].get("Recall@10", 0)
        d = pu_r10 - base_r10
        pct = d / base_r10 * 100 if base_r10 > 0 else 0
        print(f"    저자 프로필(P_u) 효과   → Recall@10 {d:+.4f} ({pct:+.1f}%)")
    if "+P_u+Ĉ<t" in results and "+P_u" in results:
        full_r10 = results["+P_u+Ĉ<t"].get("Recall@10", 0)
        pu_r10   = results["+P_u"].get("Recall@10", 0)
        d = full_r10 - pu_r10
        pct = d / pu_r10 * 100 if pu_r10 > 0 else 0
        print(f"    인용 누적(Ĉ<t) 추가효과  → Recall@10 {d:+.4f} ({pct:+.1f}%)")
    if "+P_u+Ĉ<t" in results and "Baseline" in results:
        full_r10 = results["+P_u+Ĉ<t"].get("Recall@10", 0)
        base_r10 = results["Baseline"].get("Recall@10", 0)
        d = full_r10 - base_r10
        pct = d / base_r10 * 100 if base_r10 > 0 else 0
        print(f"    전체 개선 (Baseline→Full)→ Recall@10 {d:+.4f} ({pct:+.1f}%)")
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  required=True, help="step4_results.jsonl (or json)")
    parser.add_argument("--output", default="8.Experiment/results/metrics_final.json")
    parser.add_argument("--top-k",  type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--baseline-recall10", type=float, default=None,
                        help="캡스톤 baseline Recall@10 (비교용, 예: 0.334)")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    results = load_results(args.input)
    print_full_report(results, args.top_k, args.baseline_recall10)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"최종 결과 저장 → {args.output}")


if __name__ == "__main__":
    main()
