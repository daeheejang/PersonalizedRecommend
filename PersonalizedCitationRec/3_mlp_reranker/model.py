"""Stage 4 모델 정의 — Linear / MLP Reranker.

[구조 개요]

    Input: (B, n_candidates, n_features=13)
       │
       ▼ per_query_normalize  (config 의 normalize_mode 에 따라)
            "all"       → 모든 feature 를 query 내 z-score
            "selective" → SATURATED_FEATURES 만 z-score
            "none"      → 정규화 X
       │
       ▼ FeatureAffine — learnable per-feature scale + bias (LinearReranker / MLPReranker 공유)
       │
       ▼ head(x) — 모델별 다름
            LinearReranker : Linear(13, 1) — 단일 선형층
            MLPReranker    : 2-hidden + skip → Linear → Linear → Linear → 1
       │
    Output: (B, n_candidates)  ← candidate 별 score
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

from .config import FEATURE_NAMES, SATURATED_FEATURES, NormalizeMode


# ═════════════════════════════════════════════════════════════════════════════
# Normalization helpers
# ═════════════════════════════════════════════════════════════════════════════


def _saturated_mask(feature_names: List[str]) -> torch.Tensor:
    """SATURATED_FEATURES 에 해당하는 위치만 1.0, 나머지는 0.0 인 mask 텐서.

    예: feature_names = ["semantic_score", "bib_score", "graph_score", "log_citation_count", ...]
        SATURATED_FEATURES = ["semantic_score", "bib_score", "graph_score"]
        → mask = [1.0, 1.0, 1.0, 0.0, ...]

    normalize_mode="selective" 일 때 어떤 feature 를 정규화할지 결정.
    """
    sat = set(SATURATED_FEATURES)
    mask = [1.0 if name in sat else 0.0 for name in feature_names]
    return torch.tensor(mask, dtype=torch.float32)


def per_query_normalize(
    features: torch.Tensor,
    mode: NormalizeMode,
    selective_mask: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Per-query z-score 정규화.

    같은 query 내 candidates 끼리만 비교 가능하도록, candidate 축(dim=-2)에서
    평균/표준편차를 계산하고 z-score 변환.

    [왜 query 단위로 정규화?]
    - 한 query 의 후보들끼리는 비교 의미 있지만, 다른 query 의 후보 점수와는 절대값 비교 불가
    - z-score 로 펴주면 모델이 "절대값" 대신 "query 내 상대 순위" 학습

    Args:
        features      : (..., n_candidates, n_features). 마지막 두 축이 candidate × feature.
        mode          : "none" / "all" / "selective"
        selective_mask: mode="selective" 일 때 1.0 인 feature 만 정규화 적용
        eps           : std 가 0 일 때 division by zero 방지

    Returns:
        같은 shape 의 텐서. 정규화된 값.
    """
    if mode == "none":
        # 정규화 안 함 — raw feature 그대로
        return features

    # candidate 축 기준 통계 계산
    # mean shape: (..., 1, n_features), std shape: 동일
    mean = features.mean(dim=-2, keepdim=True)
    std = features.std(dim=-2, keepdim=True).clamp(min=eps)
    normed = (features - mean) / std

    if mode == "all":
        # 모든 feature z-score 적용
        return normed

    if mode == "selective":
        # mask=1 인 feature 만 정규화, mask=0 은 raw 값 유지
        if selective_mask is None:
            raise ValueError("selective_mask is required for mode='selective'")
        # mask 를 마지막 차원에 맞춰 broadcasting 가능하게
        m = selective_mask.to(features.device).view(*([1] * (features.dim() - 1)), -1)
        # mask=1 인 위치: normed 사용, mask=0 인 위치: raw 사용
        return normed * m + features * (1.0 - m)

    raise ValueError(f"Unknown normalize_mode: {mode}")


# ═════════════════════════════════════════════════════════════════════════════
# Building blocks
# ═════════════════════════════════════════════════════════════════════════════


class FeatureAffine(nn.Module):
    """Per-feature learnable scale + bias.

    z-score 정규화 후 적용되는 affine transformation.
    - scale: 각 feature 의 중요도를 학습 가능하게
    - bias : 각 feature 의 baseline shift

    [수학적으로]
        output[..., i] = input[..., i] * scale[i] + bias[i]

    [왜 필요한가?]
    - per_query_normalize 가 z-score 로 평균=0, std=1 강제
    - 근데 어떤 feature 는 더 큰 영향력을 줘야 함 (예: semantic_score)
    - 어떤 feature 는 작은 영향 (예: source_faiss flag)
    - 이걸 학습으로 찾도록 scale/bias 를 학습 가능 파라미터로

    [parameters: 2 × n_features = 26 for our case]
    """

    def __init__(self, n_features: int):
        super().__init__()
        # 초기값: scale=1 (정규화 결과 그대로), bias=0
        self.scale = nn.Parameter(torch.ones(n_features))
        self.bias = nn.Parameter(torch.zeros(n_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # broadcasting: x shape (..., n_features), scale shape (n_features,)
        return x * self.scale + self.bias


# ═════════════════════════════════════════════════════════════════════════════
# Base reranker — shape / normalization 처리, scoring 은 subclass 의 head() 가
# ═════════════════════════════════════════════════════════════════════════════


class BaseReranker(nn.Module):
    """모든 reranker 의 공통 wrapper.

    [흐름]
        1. per_query_normalize  ← z-score
        2. FeatureAffine        ← per-feature 학습 가능 scale/bias
        3. head(x)              ← LinearReranker / MLPReranker 가 override 하는 부분
    """

    def __init__(
        self,
        n_features: int = len(FEATURE_NAMES),
        normalize_mode: NormalizeMode = "all",
        feature_names: List[str] = FEATURE_NAMES,
    ):
        super().__init__()
        self.n_features = n_features
        self.normalize_mode = normalize_mode
        # FeatureAffine 은 LinearReranker / MLPReranker 둘 다 공유 (head 앞에 적용)
        self.affine = FeatureAffine(n_features)
        # selective mode 용 mask. buffer 로 등록하면 .to(device) 시 자동 이동.
        self.register_buffer(
            "selective_mask", _saturated_mask(feature_names), persistent=False
        )

    def head(self, x: torch.Tensor) -> torch.Tensor:
        """Subclass 가 override.
        Args:  x shape (..., n_features)
        Returns: shape (..., 1)
        """
        raise NotImplementedError

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """전체 forward — 정규화 → affine → head.

        Args:
            features: (batch, n_candidates, n_features) — 학습 시
                      또는 (n_candidates, n_features) — 단일 query 추론 시

        Returns:
            scores: 마지막 feature 차원이 제거된 shape.
                    (batch, n_candidates) 또는 (n_candidates,)
        """
        # 1. per-query 정규화
        x = per_query_normalize(
            features,
            mode=self.normalize_mode,
            selective_mask=self.selective_mask,
        )
        # 2. 학습 가능한 per-feature affine
        x = self.affine(x)

        # 3. head 적용 — 2차원이면 그대로, 3차원이면 flatten → head → 다시 reshape
        if x.dim() == 2:
            # (n_candidates, n_features) → head → (n_candidates, 1) → squeeze → (n_candidates,)
            return self.head(x).squeeze(-1)

        # 3차원: (batch, n_candidates, n_features)
        batch, n_cand, n_feat = x.shape
        # candidate 들을 batch 차원처럼 펼침: (batch * n_candidates, n_features)
        # 이렇게 하면 모든 candidate 가 같은 head 가중치로 점수 계산됨 (parameter sharing)
        flat = x.reshape(batch * n_cand, n_feat)
        # head 통과 → (batch * n_candidates, 1)
        scores = self.head(flat).reshape(batch, n_cand)
        # 최종: (batch, n_candidates)
        return scores


# ═════════════════════════════════════════════════════════════════════════════
# Linear reranker — feature 별 단일 가중치 + bias
# ═════════════════════════════════════════════════════════════════════════════


class LinearReranker(BaseReranker):
    """순수 선형 모델:

        score(q, d) = w · affine(normalize(x_d)) + b

    Total learnable params:
        FeatureAffine : 2 × n_features = 26
        Linear head   : n_features + 1 = 14
        합계          : 40 params

    [장점] 해석 가능: 각 feature 의 effective weight = linear.weight × affine.scale
    [단점] 비선형 패턴 학습 불가
    """

    def __init__(
        self,
        n_features: int = len(FEATURE_NAMES),
        normalize_mode: NormalizeMode = "all",
        feature_names: List[str] = FEATURE_NAMES,
    ):
        super().__init__(n_features, normalize_mode, feature_names)
        # head 는 단순 Linear(13 → 1)
        self.linear = nn.Linear(n_features, 1)

    def head(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)

    @torch.no_grad()
    def explain_weights(self, feature_names: List[str] = FEATURE_NAMES) -> dict:
        """학습된 feature 별 weight 출력 — 모델 해석용.

        effective weight = linear.weight[i] × affine.scale[i]
            (chain rule 로 보면 두 가중치가 곱해진 게 실제 영향력)
        """
        w = self.linear.weight.detach().cpu().flatten()
        b = float(self.linear.bias.detach().cpu().item())
        scale = self.affine.scale.detach().cpu()
        bias = self.affine.bias.detach().cpu()
        effective = w * scale   # 두 가중치 곱이 실제 feature 영향력
        return {
            "bias": b,
            "per_feature": [
                {
                    "feature": name,
                    "linear_weight": float(w[i]),
                    "affine_scale": float(scale[i]),
                    "affine_bias": float(bias[i]),
                    "effective_weight": float(effective[i]),
                }
                for i, name in enumerate(feature_names)
            ],
        }


# ═════════════════════════════════════════════════════════════════════════════
# MLP reranker — 2-hidden + Skip Connection
# ═════════════════════════════════════════════════════════════════════════════


class MLPReranker(BaseReranker):
    """2-hidden-layer MLP scorer with residual skip connection.

        score(q, d) = fc_out( ReLU(fc2(h1)) + h1 )
        where h1 = Dropout( ReLU(fc1( affine(normalize(x_d)) )) )

    [구조 그림]
        input (13)
          ↓ Linear(13 → 128)
          ↓ ReLU
          ↓ Dropout(0.1)
        h1 (128) ───────────┐
          ↓ Linear(128→128) │
          ↓ ReLU            │
          ↓ + ──────────────┘  ← residual skip
        h2 (128)
          ↓ Linear(128 → 1)
        score (1)

    [Skip 의 효과]
    - gradient flow 개선 (h1 정보가 fc_out 까지 직접 전달됨)
    - identity mapping 학습 가능 (fc2 가 작은 보정만 할 수도)
    - 학습 안정성

    [Parameters with hidden_dim=128]
        FeatureAffine   :    26  (scale 13 + bias 13)
        fc1 (13 → 128)  : 1,792  (13×128 + 128)
        fc2 (128 → 128) :16,512  (128×128 + 128)
        fc_out (128→1)  :   129  (128 + 1)
        합계            :18,459 params
    """

    def __init__(
        self,
        n_features: int = len(FEATURE_NAMES),
        hidden_dim: int = 64,
        dropout: float = 0.1,
        normalize_mode: NormalizeMode = "all",
        feature_names: List[str] = FEATURE_NAMES,
    ):
        super().__init__(n_features, normalize_mode, feature_names)
        # ─── Layers ───
        # fc1, fc2 차원을 동일하게 유지 (hidden_dim → hidden_dim) → skip add 가능
        self.fc1    = nn.Linear(n_features, hidden_dim)   # 13 → 128
        self.fc2    = nn.Linear(hidden_dim, hidden_dim)   # 128 → 128
        self.fc_out = nn.Linear(hidden_dim, 1)            # 128 → 1
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ReLU()

    def head(self, x: torch.Tensor) -> torch.Tensor:
        """candidate feature → score.

        Args:  x shape (..., 13)
        Returns: shape (..., 1)
        """
        # ─── First hidden layer ───
        # 13 → 128 → ReLU → Dropout
        h1 = self.act(self.fc1(x))         # (..., 13) → (..., 128)
        h1 = self.dropout(h1)

        # ─── Second hidden layer + residual skip ───
        # 핵심: h2 = ReLU(fc2(h1)) + h1
        # 두 hidden layer 차원을 같게 두어 element-wise add 가능
        h2 = self.act(self.fc2(h1)) + h1   # (..., 128) → (..., 128) + skip

        # ─── Output projection ───
        # 128 → 1
        return self.fc_out(h2)             # (..., 128) → (..., 1)


# ═════════════════════════════════════════════════════════════════════════════
# Factory — train.py 가 호출
# ═════════════════════════════════════════════════════════════════════════════


def build_model(
    model_type: str,
    normalize_mode: NormalizeMode = "all",
    hidden_dim: int = 64,
    dropout: float = 0.1,
    n_features: int = len(FEATURE_NAMES),
) -> BaseReranker:
    """문자열로 모델 종류 선택. train.py 와 save_predictions.py 가 사용.

    Args:
        model_type: "linear" 또는 "mlp"
        normalize_mode: "none" / "all" / "selective"
        hidden_dim: MLP 의 hidden layer 크기 (linear 는 무시됨)
        dropout: MLP 의 dropout 비율 (linear 는 무시됨)
    """
    if model_type == "linear":
        return LinearReranker(n_features=n_features, normalize_mode=normalize_mode)
    if model_type == "mlp":
        return MLPReranker(
            n_features=n_features,
            hidden_dim=hidden_dim,
            dropout=dropout,
            normalize_mode=normalize_mode,
        )
    raise ValueError(f"Unknown model_type: {model_type!r} (expected 'linear' or 'mlp')")


# 하위 호환성 — 옛 코드에서 `from .model import Reranker` 형태 import 지원
Reranker = MLPReranker
