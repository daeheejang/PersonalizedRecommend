"""
stage3_rank.py — 1차 랭킹 MLP → top-30 컷

입력: step2_graph.jsonl, embedding_db.pkl, candidates.jsonl
      (선택) first_stage_mlp.pt — 없으면 feature 가중합으로 폴백
출력: step3_top30.jsonl
  {paper_id, query, gold, top30_pids, feature_scores}

메트릭:
  - Gold Recall@30 (top-30에 gold가 얼마나 살아남는가)
  - Gold Recall@10/20
  - Mean Reciprocal Rank (MRR) @30
  - Gold가 top-30에서 탈락한 비율
  - feature별 평균값 (pos vs neg)

실행:
  python 8.Experiment/stage3_rank.py \
      --input 8.Experiment/results/step2_graph.jsonl \
      --candidates-jsonl archive3/candidates.jsonl \
      --embedding-db archive3/embedding_db.pkl \
      --output 8.Experiment/results/step3_top30.jsonl \
      --mlp-ckpt muffle_results/stage4/mlp_h128_d0.1_norm-all_lr1e-3_wd1e-4_pw0.2_t1.0_e20_bs32/best.pt \
      --top-k 30
"""

import argparse
import json
import math
import os
import pickle
import sys
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# MLP 모델 (있을 때만)
try:
    import torch
    sys.path.insert(0, os.path.dirname(__file__))
    from first_stage_mlp import FirstStageMLP, load_mlp
    TORCH_OK = True
except ImportError:
    TORCH_OK = False

W_SEMANTIC = 0.5
W_BIB      = 0.3
W_GRAPH    = 0.2
BIB_TOP_K  = 5
CURRENT_YEAR = 2026


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def minmax_norm(vals: List[float]) -> List[float]:
    mn, mx = min(vals), max(vals)
    if mx - mn < 1e-8:
        return [0.0] * len(vals)
    return [(v - mn) / (mx - mn) for v in vals]


def load_candidates_meta(path: str) -> Dict[str, Dict]:
    meta = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line.strip())
            pid = obj.get("paper_id")
            if pid:
                meta[pid] = obj
    return meta


def build_features(
    all_pids: List[str],
    faiss_hits: List[List],
    graph_scores: Dict[str, float],
    embedding_db: Dict[str, np.ndarray],
    query_vec: Optional[np.ndarray],
    bib_pids: List[str],
    meta: Dict[str, Dict],
) -> List[List[float]]:
    faiss_set = {h[0] for h in faiss_hits}
    faiss_score_map = {h[0]: h[1] for h in faiss_hits}

    # bib vectors: faiss top-5 기반 (gold 사용 시 leakage)
    bib_vecs = [embedding_db[h[0]] for h in faiss_hits[:5] if h[0] in embedding_db]

    raw = []
    for pid in all_pids:
        # semantic
        if pid in faiss_set:
            sem = faiss_score_map[pid]
        elif query_vec is not None and pid in embedding_db:
            sem = cosine_sim(query_vec, embedding_db[pid])
        else:
            sem = 0.0

        # bib
        bib = 0.0
        if bib_vecs and pid in embedding_db:
            sims = sorted([cosine_sim(embedding_db[pid], bv) for bv in bib_vecs], reverse=True)
            bib = float(np.mean(sims[:BIB_TOP_K])) if sims else 0.0

        # graph
        graph = graph_scores.get(pid, 0.0)

        # recency
        year = (meta.get(pid) or {}).get("year")
        recency = 1.0 / (1.0 + max(0, CURRENT_YEAR - year)) if year else 0.0

        # citation count
        cc = (meta.get(pid) or {}).get("citation_count") or 0
        cit_log = float(np.log1p(cc))

        raw.append([sem, bib, graph, cit_log, recency])

    # 컬럼별 min-max 정규화
    n = len(raw)
    if n == 0:
        return []
    for col in range(5):
        vals = [raw[i][col] for i in range(n)]
        normed = minmax_norm(vals)
        for i in range(n):
            raw[i][col] = normed[i]
    return raw


def score_with_weighted_sum(feats: List[List[float]]) -> List[float]:
    scores = []
    for f in feats:
        s = W_SEMANTIC * f[0] + W_BIB * f[1] + W_GRAPH * f[2]
        scores.append(s)
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",            required=True,  help="step2_graph.jsonl")
    parser.add_argument("--candidates-jsonl", required=True)
    parser.add_argument("--embedding-db",     required=True)
    parser.add_argument("--output",           default="8.Experiment/results/step3_top30.jsonl")
    parser.add_argument("--mlp-ckpt",         default=None,   help="first_stage_mlp.pt (없으면 가중합)")
    parser.add_argument("--top-k",    type=int, default=30)
    parser.add_argument("--device",   default="cuda")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    # MLP 로드
    mlp = None
    use_mlp = False
    if args.mlp_ckpt and os.path.exists(args.mlp_ckpt) and TORCH_OK:
        print(f"[MLP] 체크포인트 로드: {args.mlp_ckpt}")
        mlp = load_mlp(args.mlp_ckpt, device=args.device)
        use_mlp = True
    else:
        print("[가중합] MLP 없음 → feature 가중합 사용 (W_SEM=0.5, W_BIB=0.3, W_GRAPH=0.2)")

    print("candidates 메타데이터 로드 중 …")
    meta = load_candidates_meta(args.candidates_jsonl)

    print("Embedding DB 로드 중 …")
    with open(args.embedding_db, "rb") as f:
        embedding_db: Dict[str, np.ndarray] = pickle.load(f)
    print(f"  embedding_db: {len(embedding_db):,}")

    print(f"1차 랭킹 중 (top-{args.top_k}) …")

    # 누적 통계
    total = 0
    recall_topk_hits  = {k: 0 for k in [10, 20, args.top_k]}
    recall_topk_gold  = 0
    mrr_sum = 0.0

    # feature별 통계 (pos vs neg)
    feat_pos = [[] for _ in range(5)]  # gold in top30
    feat_neg = [[] for _ in range(5)]  # non-gold in top30

    with open(args.input, encoding="utf-8") as in_f, \
         open(args.output, "w", encoding="utf-8") as out_f:

        for line in tqdm(in_f):
            item = json.loads(line.strip())
            gold_set = set(item["gold"])
            faiss_hits  = item["faiss_hits"]
            graph_hits  = item.get("graph_hits", [])
            graph_scores: Dict[str, float] = item.get("graph_scores", {})
            all_pids = item.get("all_pids") or \
                       [h[0] for h in faiss_hits] + [h[0] for h in graph_hits]

            if not all_pids:
                continue

            # feature 계산
            feats = build_features(
                all_pids, faiss_hits, graph_scores,
                embedding_db, None, [h[0] for h in faiss_hits[:5]], meta,
            )
            if not feats:
                continue

            # 스코어링
            if use_mlp:
                import torch
                x = torch.tensor(feats, dtype=torch.float32).to(args.device)
                with torch.no_grad():
                    scores = torch.sigmoid(mlp(x)).cpu().tolist()
            else:
                scores = score_with_weighted_sum(feats)

            # 정렬 → top-K
            ranked = sorted(zip(all_pids, scores, feats),
                            key=lambda x: x[1], reverse=True)
            top_pids   = [r[0] for r in ranked[:args.top_k]]
            top_scores = [r[1] for r in ranked[:args.top_k]]
            top_feats  = [r[2] for r in ranked[:args.top_k]]

            # 지표 누적
            total += 1
            for g in gold_set:
                recall_topk_gold += 1

            for k in recall_topk_hits:
                hits = sum(1 for p in top_pids[:k] if p in gold_set)
                recall_topk_hits[k] += hits

            # MRR
            for rank, pid in enumerate(top_pids, 1):
                if pid in gold_set:
                    mrr_sum += 1.0 / rank
                    break

            # feature 분포 (top30 기준)
            for pid, feat in zip(top_pids, top_feats):
                if pid in gold_set:
                    for i, v in enumerate(feat):
                        feat_pos[i].append(v)
                else:
                    for i, v in enumerate(feat):
                        feat_neg[i].append(v)

            out_f.write(json.dumps({
                "paper_id":      item["paper_id"],
                "query_id":      item.get("query_id", ""),
                "query":         item["query"],
                "gold":          item["gold"],
                "top30_pids":    top_pids,
                "top30_scores":  [round(s, 6) for s in top_scores],
            }, ensure_ascii=False) + "\n")

    # ── 메트릭 출력 ──────────────────────────────────────────────────────────────
    print("\n" + "="*55)
    print(f"  Stage 3 — 1차 랭킹 (top-{args.top_k}) 결과")
    print(f"  방식: {'MLP' if use_mlp else 'Feature 가중합'}")
    print("="*55)
    print(f"  처리 쿼리 수          : {total:,}")
    print("-"*55)
    for k in sorted(recall_topk_hits.keys()):
        r = recall_topk_hits[k] / recall_topk_gold if recall_topk_gold > 0 else 0
        print(f"  Gold Recall@{k:<3}        : {r:.4f}  ({recall_topk_hits[k]:,}/{recall_topk_gold:,})")
    mrr = mrr_sum / total if total > 0 else 0
    print(f"  MRR@{args.top_k}              : {mrr:.4f}")
    print("-"*55)

    feat_names = ["semantic", "bib", "graph", "cit_log", "recency"]
    print(f"  {'Feature':<12}  {'Pos(gold) mean':>16}  {'Neg mean':>12}  {'Delta':>8}")
    print(f"  {'-'*52}")
    for i, name in enumerate(feat_names):
        pos_mean = float(np.mean(feat_pos[i])) if feat_pos[i] else 0.0
        neg_mean = float(np.mean(feat_neg[i])) if feat_neg[i] else 0.0
        delta    = pos_mean - neg_mean
        print(f"  {name:<12}  {pos_mean:>16.4f}  {neg_mean:>12.4f}  {delta:>+8.4f}")
    print("="*55)
    print(f"\n저장 완료 → {args.output}")


if __name__ == "__main__":
    main()
