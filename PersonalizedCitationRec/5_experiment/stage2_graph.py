"""
stage2_graph.py — Graph Expansion (top-150 → top-300)

입력: step1_faiss.jsonl, citation_graph.pkl, candidates.jsonl
출력: step2_graph.jsonl
  {paper_id, query, gold, faiss_hits, graph_hits, graph_scores, all_pids}

메트릭:
  - 평균 FAISS 후보 수
  - 평균 그래프 확장 수
  - gold Recall@300 (앞단 커버리지)
  - 그래프 커버리지 (gold 중 그래프 경유 발견 비율)

실행:
  python 8.Experiment/stage2_graph.py \
      --input 8.Experiment/results/step1_faiss.jsonl \
      --candidates-jsonl archive3/candidates.jsonl \
      --citation-graph archive3/citation_graph.pkl \
      --output 8.Experiment/results/step2_graph.jsonl \
      --n-graph 150
"""

import argparse
import json
import math
import os
import pickle
import zipfile
from collections import defaultdict
from typing import Dict, List, Set, Tuple

from tqdm import tqdm


def load_citation_graph(path: str):
    if path.endswith(".zip"):
        with zipfile.ZipFile(path, "r") as zf:
            with zf.open("citation_graph.pkl") as f:
                data = pickle.load(f)
    else:
        with open(path, "rb") as f:
            data = pickle.load(f)
    if "forward" in data and "backward" in data:
        return data["forward"], data["backward"]
    print("[경고] citation_graph 형식 미인식 → 그래프 확장 비활성화")
    return {}, {}


def load_candidates(path: str) -> Set[str]:
    pids = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line.strip())
            pid = obj.get("paper_id")
            if pid:
                pids.add(pid)
    return pids


def graph_expand(
    faiss_hits: List[List],
    forward: Dict,
    backward: Dict,
    candidates: Set[str],
    n_graph: int = 150,
    lambda_ref: float = 1.0,
    lambda_cite: float = 0.7,
) -> Tuple[List[List], Dict[str, float]]:
    faiss_set = {h[0] for h in faiss_hits}
    graph_scores: Dict[str, float] = {}

    for pid, fscore in faiss_hits:
        for ref in forward.get(pid, []):
            if ref in candidates:
                graph_scores[ref] = graph_scores.get(ref, 0.0) + lambda_ref * fscore
        for cit in backward.get(pid, []):
            if cit in candidates:
                graph_scores[cit] = graph_scores.get(cit, 0.0) + lambda_cite * fscore

    new_cands = [(p, s) for p, s in graph_scores.items() if p not in faiss_set]
    new_cands.sort(key=lambda x: x[1], reverse=True)
    graph_hits = [[p, s] for p, s in new_cands[:n_graph]]
    return graph_hits, graph_scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",            required=True,  help="step1_faiss.jsonl")
    parser.add_argument("--candidates-jsonl", required=True)
    parser.add_argument("--citation-graph",   required=True)
    parser.add_argument("--output",           default="8.Experiment/results/step2_graph.jsonl")
    parser.add_argument("--n-graph",  type=int, default=150)
    parser.add_argument("--lambda-ref",  type=float, default=1.0)
    parser.add_argument("--lambda-cite", type=float, default=0.7)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    print("[1/3] Citation Graph 로드 중 …")
    forward, backward = load_citation_graph(args.citation_graph)
    print(f"  forward={len(forward):,}  backward={len(backward):,}")

    print("[2/3] Candidates 로드 중 …")
    candidates = load_candidates(args.candidates_jsonl)
    print(f"  candidates={len(candidates):,}")

    print("[3/3] 그래프 확장 중 …")

    # 누적 통계
    total = 0
    sum_faiss = 0
    sum_graph = 0
    sum_total = 0

    recall_300_hits = 0
    recall_300_gold = 0
    graph_coverage_hits = 0  # gold 중 graph 경유로 발견된 것
    graph_coverage_gold = 0

    gold_in_faiss_total = 0
    gold_in_graph_total = 0

    with open(args.input, encoding="utf-8") as in_f, \
         open(args.output, "w", encoding="utf-8") as out_f:

        lines = in_f.readlines()
        for line in tqdm(lines):
            item = json.loads(line.strip())
            gold: List[str] = item["gold"]
            faiss_hits: List[List] = item["faiss_hits"]

            graph_hits, graph_scores = graph_expand(
                faiss_hits, forward, backward, candidates, args.n_graph,
                args.lambda_ref, args.lambda_cite,
            )

            all_pids = [h[0] for h in faiss_hits] + [h[0] for h in graph_hits]
            all_set  = set(all_pids)
            faiss_set = {h[0] for h in faiss_hits}
            graph_set = {h[0] for h in graph_hits}
            gold_set  = set(gold)

            # 통계 누적
            total += 1
            sum_faiss += len(faiss_hits)
            sum_graph += len(graph_hits)
            sum_total += len(all_pids)

            for g in gold_set:
                recall_300_gold += 1
                if g in all_set:
                    recall_300_hits += 1

                graph_coverage_gold += 1
                if g in graph_set:
                    graph_coverage_hits += 1
                if g in faiss_set:
                    gold_in_faiss_total += 1
                if g in graph_set:
                    gold_in_graph_total += 1

            record = {
                "paper_id":    item["paper_id"],
                "query":       item["query"],
                "gold":        gold,
                "faiss_hits":  faiss_hits,
                "graph_hits":  graph_hits,
                "graph_scores": {k: round(v, 6) for k, v in
                                 list(graph_scores.items())[:500]},  # 저장 크기 제한
                "all_pids":    all_pids,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # ── 메트릭 출력 ──────────────────────────────────────────────────────────────
    print("\n" + "="*55)
    print("  Stage 2 — Graph Expansion 결과")
    print("="*55)
    print(f"  처리 쿼리 수          : {total:,}")
    print(f"  평균 FAISS 후보       : {sum_faiss/total:.1f}")
    print(f"  평균 Graph 확장       : {sum_graph/total:.1f}")
    print(f"  평균 전체 후보        : {sum_total/total:.1f}")
    print("-"*55)
    recall_300 = recall_300_hits / recall_300_gold if recall_300_gold > 0 else 0
    graph_cov  = graph_coverage_hits / graph_coverage_gold if graph_coverage_gold > 0 else 0
    faiss_gold_rate = gold_in_faiss_total / recall_300_gold if recall_300_gold > 0 else 0
    graph_gold_rate = gold_in_graph_total / recall_300_gold if recall_300_gold > 0 else 0
    print(f"  Gold Recall@300       : {recall_300:.4f}  ({recall_300_hits:,}/{recall_300_gold:,})")
    print(f"  Gold FAISS 발견율     : {faiss_gold_rate:.4f}")
    print(f"  Gold Graph 발견율     : {graph_gold_rate:.4f}  (추가 발견)")
    print("="*55)
    print(f"\n저장 완료 → {args.output}")


if __name__ == "__main__":
    main()
