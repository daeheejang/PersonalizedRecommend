"""first_stage_mlp.py — Stage3용 5-feature MLP 모델 정의 + 로드 함수.

stage3_rank.py 가 --mlp-ckpt 옵션 사용 시 이 파일을 import.

구조:
    Input (N, 5)  — [semantic, bib, graph, cit_log, recency]
       ↓ Linear(5 → 64) → ReLU → Dropout
    h1 (64) ─────────────┐
       ↓ Linear(64 → 64) │
       ↓ ReLU            │
       ↓ + ──────────────┘  ← residual skip
    h2 (64)
       ↓ Linear(64 → 1) → squeeze
    score (N,)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class FirstStageMLP(nn.Module):
    """2-hidden-layer MLP with residual skip for stage3 candidate ranking.

    Input feature order (must match stage3_rank.py build_features output):
        0: semantic   — FAISS/cosine score
        1: bib        — bibliography cosine similarity
        2: graph      — citation graph score
        3: cit_log    — log1p(citation_count)
        4: recency    — 1/(1+max(0, year_diff))
    """

    def __init__(
        self,
        n_features: int = 5,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_features = n_features
        self.fc1     = nn.Linear(n_features, hidden_dim)
        self.fc2     = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out  = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)
        self.act     = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, n_features)  — N candidates, 5 features each
        Returns:
            scores: (N,)
        """
        h1 = self.dropout(self.act(self.fc1(x)))    # (N, 64)
        h2 = self.act(self.fc2(h1)) + h1            # (N, 64) + skip
        return self.fc_out(h2).squeeze(-1)           # (N,)


def load_mlp(ckpt_path: str, device: str = "cpu") -> FirstStageMLP:
    """체크포인트 로드 → eval 모드 FirstStageMLP 반환.

    stage3_rank.py 가 --mlp-ckpt 에서 호출.
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg  = ckpt.get("config", {})
    model = FirstStageMLP(
        n_features = cfg.get("n_features", 5),
        hidden_dim = cfg.get("hidden_dim", 64),
        dropout    = cfg.get("dropout", 0.1),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"[load_mlp] loaded from {ckpt_path}  "
          f"(epoch={ckpt.get('epoch','?')}, "
          f"valid_Recall@10={ckpt.get('valid_metrics',{}).get('Recall@10', '?'):.4f})")
    return model
