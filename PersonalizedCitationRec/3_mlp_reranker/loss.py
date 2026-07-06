"""Stage 4 학습 손실 함수 — Listwise + Pairwise 결합.

[학습 목표]
    Stage 4 MLP 가 한 query 의 candidates 점수를 매길 때,
    정답(is_target=1)이 높은 점수를 받고 오답(is_target=0)이 낮은 점수를 받도록.

[두 가지 손실의 역할]
    1. listwise (메인) — 전체 candidates 의 softmax 분포를 정답 위치로 모음
    2. pairwise (보조) — 각 positive-negative 쌍의 score 차이를 직접 키움

    combined = listwise + pairwise_weight × pairwise   (보통 weight=0.2)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def listwise_softmax_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Multi-positive listwise loss (differentiable ranking).

    [수식]
        한 query 의 candidates {d_1, d_2, ..., d_n}, 정답 집합 T:
            P(d_i) = exp(s_i / τ) / Σ_j exp(s_j / τ)        ← softmax 확률
            L = - (1/|T|) Σ_{d ∈ T} log P(d)                ← 정답들의 log-likelihood 평균

    [의미]
    - 모든 candidates 의 score 를 softmax 로 확률 분포로 변환
    - 정답 위치의 확률을 1 에 가깝게 키우려고 학습
    - temperature τ: 작을수록 분포가 sharper (top score 가 거의 모든 확률 차지)
                     클수록 분포가 flatter (모든 candidate 가 비슷한 확률)
    - τ=1.0 이 default. 너무 작으면 학습 불안정, 너무 크면 약한 신호

    [Multi-positive 처리]
    - 한 query 에 정답이 여러 개일 수 있음 (target_ids 가 list)
    - 모든 정답의 log P 를 평균내어 loss 로 사용
    - 일반 cross entropy 와 달리 정답이 여러 개여도 OK

    Args:
        scores: (n_candidates,) 또는 (batch, n_candidates) — 모델 출력
        labels: 같은 shape — binary relevance (1.0 = 정답, 0.0 = 오답)
        temperature: softmax temperature

    Returns:
        scalar tensor — 배치 평균 loss
    """
    # 1D → 2D 로 unsqueeze (batch 차원 추가)
    if scores.dim() == 1:
        scores = scores.unsqueeze(0)
        labels = labels.unsqueeze(0)

    batch_size = scores.size(0)
    losses = []

    # query 단위로 loss 계산
    for b in range(batch_size):
        s = scores[b]         # (n_candidates,)
        y = labels[b]         # (n_candidates,)
        # 정답 mask
        pos_mask = y > 0.5
        n_pos = int(pos_mask.sum().item())

        # 정답이 하나도 없는 query 는 skip (학습 신호 X)
        # 이 경우 모든 candidate 가 negative 라서 listwise 가 의미 없음
        if n_pos == 0:
            continue

        # softmax 적용 (numerical stable 한 log_softmax 사용)
        # log_probs[i] = log P(d_i)
        log_probs = F.log_softmax(s / temperature, dim=0)

        # 정답들의 log P 평균 → negative log likelihood
        # 정답이 여러 개면 평균 내서 한 query 의 loss 로 사용
        losses.append(-log_probs[pos_mask].mean())

    # 모든 query 가 skip 됐을 때 fallback (gradient 끊김 방지를 위해 0.0 * scores)
    if not losses:
        return scores.sum() * 0.0

    # 배치 평균
    return torch.stack(losses).mean()


def pairwise_logistic_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.0,
) -> torch.Tensor:
    """All-pairs pairwise hinge loss (softplus 형태).

    [수식]
        한 query 의 positive 집합 T, negative 집합 N:
            L = mean_{t ∈ T, n ∈ N} softplus( -(s_t - s_n - margin) )

        softplus(x) = log(1 + exp(x))  ← smooth hinge

    [의미]
    - positive 의 score 가 negative 의 score 보다 (margin 만큼) 크길 원함
    - s_t - s_n > margin 이면 loss ≈ 0
    - s_t - s_n < margin 이면 loss > 0
    - softplus 라 미분 가능 (gradient 가 hinge 보다 부드러움)

    [listwise vs pairwise]
    - listwise: 전체 분포를 한 번에 봄 (글로벌 신호)
    - pairwise: 모든 positive-negative 쌍을 봄 (local margin 학습)
    - 두 가지를 결합하면 학습이 더 안정적이고 ranking quality 향상

    [복잡도]
    - |T| × |N| 개의 pair 를 모두 계산 → 한 query 의 225 candidates 에 정답 3개 있으면 3 × 222 = 666 pairs

    Args:
        scores: (n_candidates,) 또는 (batch, n_candidates)
        labels: 같은 shape, binary
        margin: 원하는 score 차이 (보통 0)

    Returns:
        scalar tensor — 배치 평균 loss
    """
    # 1D → 2D
    if scores.dim() == 1:
        scores = scores.unsqueeze(0)
        labels = labels.unsqueeze(0)

    batch_losses = []
    for b in range(scores.size(0)):
        s = scores[b]
        y = labels[b]

        # positive / negative index 추출
        pos_idx = (y > 0.5).nonzero(as_tuple=False).squeeze(-1)
        neg_idx = (y <= 0.5).nonzero(as_tuple=False).squeeze(-1)

        # 한 쪽이 비면 pair 만들 수 없음 → skip
        if pos_idx.numel() == 0 or neg_idx.numel() == 0:
            continue

        # broadcasting trick:
        # s_pos shape: (|T|, 1), s_neg shape: (1, |N|)
        # → s_pos - s_neg shape: (|T|, |N|) — 모든 pair 의 score 차이
        s_pos = s[pos_idx].unsqueeze(1)
        s_neg = s[neg_idx].unsqueeze(0)

        # softplus(-(s_pos - s_neg - margin)) = log(1 + exp(-(s_pos - s_neg - margin)))
        # 즉 s_pos > s_neg + margin 이면 작은 loss, 반대면 큰 loss
        batch_losses.append(F.softplus(-(s_pos - s_neg - margin)).mean())

    if not batch_losses:
        return scores.sum() * 0.0
    return torch.stack(batch_losses).mean()


def combined_ranking_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 1.0,
    pairwise_weight: float = 0.2,
) -> dict[str, torch.Tensor]:
    """Listwise + λ × Pairwise 결합 손실.

    [최종 학습 loss]
        loss = listwise(scores, labels) + pairwise_weight × pairwise(scores, labels)

    [가중치 의미]
    - pairwise_weight 가 작으면 listwise 위주 (글로벌 정렬 강조)
    - 크면 pairwise 위주 (local margin 강조)
    - 0.2 가 경험적으로 잘 됨 (listwise 가 메인, pairwise 가 보조)

    Returns:
        dict 형태로 세 가지 loss 반환 (logging 용)
            {
              "loss":     최종 결합 loss (gradient 흐름),
              "listwise": listwise 만 (참고용),
              "pairwise": pairwise 만 (참고용),
            }
    """
    lw = listwise_softmax_loss(scores, labels, temperature=temperature)
    pw = pairwise_logistic_loss(scores, labels)
    total = lw + pairwise_weight * pw
    return {"loss": total, "listwise": lw, "pairwise": pw}
