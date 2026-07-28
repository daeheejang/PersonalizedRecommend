"""Stage 4 평가 지표 — Recall@K, NDCG@K, MRR, mean rank.

[측정하는 것]
    한 query 의 (ranked_ids, target_ids) 쌍 → 한 줄로 정량 평가.

    ranked_ids : 모델이 점수순으로 정렬한 paper_id 리스트
    target_ids : 실제 인용된 paper_id 집합 (정답)

[주요 metric 의미]
    Recall@K : 정답들 중 상위 K 등 안에 들어온 비율
    NDCG@K   : rank 가 위일수록 가중치 큼 (top-K 정확도 강조)
    MRR      : 첫 정답의 reciprocal rank — 0.5 면 평균 2등에 첫 정답
"""
from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Set

import torch

from .config import MRR_K, NDCG_K_LIST, RECALL_K_LIST


def recall_at_k(ranked_ids: Sequence[str], target_ids: Set[str], k: int) -> float:
    """Recall@K — 정답 중 상위 K개 안에 들어온 비율.

    [수식]
        Recall@K = |top_K(ranked) ∩ target| / |target|

    예시:
        ranked = [A, B, C, D, E, ...] (점수순)
        target = {A, C, X, Y}      (정답 4개)
        Recall@3: top-3 = {A, B, C}, 교집합 = {A, C} → 2/4 = 0.5
        Recall@5: top-5 = {A, B, C, D, E}, 교집합 = {A, C} → 2/4 = 0.5

    target_ids 가 비면 0.0 (분모 0 방지).
    """
    if not target_ids:
        return 0.0
    top_k = set(ranked_ids[:k])
    return len(top_k & target_ids) / len(target_ids)


def mrr_at_k(ranked_ids: Sequence[str], target_ids: Set[str], k: int = MRR_K) -> float:
    """Mean Reciprocal Rank @ K — 첫 정답의 reciprocal rank.

    [수식]
        ranked 의 상위 K개에서 정답을 찾고, 그 rank 의 reciprocal 반환.
        rank=1 → 1.0, rank=2 → 0.5, rank=10 → 0.1
        K 안에 정답 없으면 0.0

    [의미]
    - 단일 정답 시나리오에 잘 맞는 지표
    - 첫 정답이 얼마나 위에 있는가 = "사용자가 얼마나 빨리 정답을 찾는가"
    """
    if not target_ids:
        return 0.0
    for rank, pid in enumerate(ranked_ids[:k], start=1):
        if pid in target_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[str], target_ids: Set[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain @ K (binary relevance).

    [수식]
        DCG@K  = Σ_{i=1..K}  rel(i) / log2(i+1)        ← 정답이면 rel=1, 아니면 0
        IDCG@K = Σ_{i=1..n}  1 / log2(i+1)             ← 정답들이 top 에 다 모인 이상적 경우
                  n = min(|target|, K)
        NDCG@K = DCG@K / IDCG@K

    [의미]
    - Recall@K 는 "K 등 안에 정답 있나 없나" 만 봄
    - NDCG 는 "K 등 안에서 정답이 얼마나 위쪽에 있나" 까지 봄
    - 정답이 1등이면 큰 점수, 10등이면 작은 점수
    - 0~1 사이로 정규화 (Recall 과 비교 가능)
    """
    if not target_ids:
        return 0.0

    # DCG: 정답이 등장한 위치마다 discount 적용한 점수 누적
    dcg = 0.0
    for rank, pid in enumerate(ranked_ids[:k], start=1):
        if pid in target_ids:
            dcg += 1.0 / math.log2(rank + 1)

    # IDCG: 정답들이 모두 top 에 있는 이상적 시나리오
    # 정답이 K개보다 많으면 K 만큼만 (그 이상은 K 안에 못 들어가니까)
    n_ideal = min(len(target_ids), k)
    if n_ideal == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, n_ideal + 1))

    return dcg / idcg if idcg > 0 else 0.0


def first_target_rank(
    ranked_ids: Sequence[str], target_ids: Set[str]
) -> Optional[int]:
    """첫 정답의 rank (1-based). 정답이 없으면 None.

    예: ranked = [X, A, Y, B], target={A, B} → 첫 정답 A 가 rank=2 → 반환 2
    """
    if not target_ids:
        return None
    for rank, pid in enumerate(ranked_ids, start=1):
        if pid in target_ids:
            return rank
    return None


def mean_target_rank(
    ranked_ids: Sequence[str], target_ids: Set[str]
) -> Optional[float]:
    """한 query 의 모든 정답들의 rank 평균.

    예: ranked = [X, A, Y, B, Z], target={A, B}
        A rank=2, B rank=4 → 평균 (2+4)/2 = 3.0

    [의미]
    - "정답들이 평균적으로 몇 등에 있는가"
    - 낮을수록 좋음
    - Recall 과 보완 — Recall 이 비슷해도 mean_rank 가 낮으면 더 좋은 ranking
    """
    if not target_ids:
        return None
    ranks: List[int] = []
    for rank, pid in enumerate(ranked_ids, start=1):
        if pid in target_ids:
            ranks.append(rank)
    if not ranks:
        return None
    return sum(ranks) / len(ranks)


# ═════════════════════════════════════════════════════════════════════════════
# Batch 평가 — train.py 의 valid/test loop 에서 호출
# ═════════════════════════════════════════════════════════════════════════════


def evaluate_batch(
    scores: torch.Tensor,
    paper_ids: List[List[str]],
    target_ids: List[List[str]],
    k_list: Iterable[int] = RECALL_K_LIST,
    ndcg_k_list: Iterable[int] = NDCG_K_LIST,
) -> dict[str, float]:
    """한 batch 의 평가 — 위 함수들을 query 별로 호출 후 평균.

    Args:
        scores    : (batch, n_candidates) — 모델 출력
        paper_ids : List of (batch 개) — 각 inner list = 한 query 의 paper_id 리스트
        target_ids: List of (batch 개) — 각 inner list = 한 query 의 정답 paper_id 리스트
        k_list    : Recall 계산할 K 값들
        ndcg_k_list: NDCG 계산할 K 값들

    Returns:
        dict[str, float] — 각 metric 의 batch 평균
            예: {"Recall@5": 0.21, "Recall@10": 0.34, ..., "MRR": 0.18, ...}
    """
    k_list = list(k_list)
    ndcg_k_list = list(ndcg_k_list)

    # 각 K 별로 list 에 모음 (나중에 평균)
    recalls = {k: [] for k in k_list}
    ndcgs = {k: [] for k in ndcg_k_list}
    mrrs: List[float] = []
    mean_ranks: List[float] = []

    n_queries_with_target = 0   # 정답 있는 query 수 (mean_rank 의 분모)

    for b in range(scores.size(0)):
        # 점수 기준 내림차순 정렬 → ranked paper_ids 생성
        order = torch.argsort(scores[b], descending=True).tolist()
        ranked = [paper_ids[b][i] for i in order]
        targets = set(target_ids[b])

        if not targets:
            # 정답 없는 query 는 모든 metric 0 으로 처리
            # (단, 통계 평균에 0 추가는 이중 계산 위험. 여기서는 그대로 추가)
            for k in k_list:
                recalls[k].append(0.0)
            for k in ndcg_k_list:
                ndcgs[k].append(0.0)
            mrrs.append(0.0)
            continue

        n_queries_with_target += 1
        # 각 K 별 Recall, NDCG, MRR 계산
        for k in k_list:
            recalls[k].append(recall_at_k(ranked, targets, k))
        for k in ndcg_k_list:
            ndcgs[k].append(ndcg_at_k(ranked, targets, k))
        mrrs.append(mrr_at_k(ranked, targets))

        # mean_rank 는 정답 있을 때만 계산
        mr = mean_target_rank(ranked, targets)
        if mr is not None:
            mean_ranks.append(mr)

    # 모든 metric 의 batch 평균 계산
    out: dict[str, float] = {}
    for k in k_list:
        out[f"Recall@{k}"] = sum(recalls[k]) / max(len(recalls[k]), 1)
    for k in ndcg_k_list:
        out[f"NDCG@{k}"] = sum(ndcgs[k]) / max(len(ndcgs[k]), 1)
    out["MRR"] = sum(mrrs) / max(len(mrrs), 1)
    out["mean_target_rank"] = (
        sum(mean_ranks) / len(mean_ranks) if mean_ranks else float("nan")
    )
    out["n_queries_with_target"] = float(n_queries_with_target)
    return out


def aggregate_metrics(metrics_list: List[dict[str, float]]) -> dict[str, float]:
    """여러 batch 의 metrics 를 합쳐서 전체 평균.

    Train epoch / test 전체 결과 산출 시 사용.

    [평균 방식]
    - 대부분 metric: 단순 평균 (모든 batch 의 평균값을 평균)
    - mean_target_rank: weighted average — 각 batch 의 query 수로 가중

    Args:
        metrics_list: 각 batch 의 dict 들 리스트.
                      [evaluate_batch 결과, evaluate_batch 결과, ...]

    Returns:
        dict[str, float] — 모든 batch 종합 평균
    """
    if not metrics_list:
        return {}

    # 모든 batch 의 정답있는 query 수 합
    total_with_target = sum(m.get("n_queries_with_target", 0.0) for m in metrics_list)

    out: dict[str, float] = {}
    keys = metrics_list[0].keys()
    for k in keys:
        if k == "n_queries_with_target":
            # 합산
            out[k] = total_with_target
        elif k == "mean_target_rank":
            # weighted average — batch 마다 정답 있는 query 수가 다르므로
            num = 0.0
            den = 0.0
            for m in metrics_list:
                mtr = m.get("mean_target_rank")
                w = m.get("n_queries_with_target", 0.0)
                if mtr is not None and not math.isnan(mtr) and w > 0:
                    num += mtr * w
                    den += w
            out[k] = (num / den) if den > 0 else float("nan")
        else:
            # 단순 평균
            out[k] = sum(m[k] for m in metrics_list) / len(metrics_list)
    return out
