"""
model.py — 개인화 Cross-Encoder (v1)

구조:
  텍스트 경로 (Query)
    [CLS] c_t [SEP] 후보 title+abstract [SEP]
    → MiniLM-L6 self-attention → [CLS] 벡터 (dim=384)

  상태 경로 (Key/Value)
    P_u + Ĉ<t SPECTER2 임베딩 (dim=768)
    → MLP → type embedding 추가 → K/V memory

  Cross-attention
    Q = [CLS],  K/V = 상태 memory
    → gate(0 초기화) + 잔차 + LN

  출력
    융합 [CLS] → Linear → 후보 적합도 점수
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel


# ── 상수 ──────────────────────────────────────────────────────────────────────
CE_MODEL   = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CE_DIM     = 384      # MiniLM-L6 hidden size
STATE_DIM  = 768      # SPECTER2 임베딩 차원
ATTN_HEADS = 4
TYPE_PROFILE = 0      # P_u 논문
TYPE_INDOC   = 1      # Ĉ<t 논문


class PersonalizedCrossEncoder(nn.Module):
    """
    개인화 Cross-Encoder.

    forward() 입력:
        input_ids, attention_mask  : CE 입력 토큰 (batch, seq_len)
        state_embeds               : 상태 임베딩 (batch, n_state, STATE_DIM)
        state_types                : 타입 레이블 (batch, n_state)  0=profile 1=in-doc
        state_mask                 : 유효 상태 마스크 (batch, n_state) True=유효

    forward() 출력:
        scores : (batch,) 각 후보의 적합도 점수
    """

    def __init__(
        self,
        ce_model_name: str = CE_MODEL,
        state_dim: int = STATE_DIM,
        attn_heads: int = ATTN_HEADS,
        dropout: float = 0.1,
        gate_value: float = 0.5,   # 고정 gate 값 (학습 안 함)
    ):
        super().__init__()
        self.ce_dim = CE_DIM

        # ── 텍스트 경로: CE 본체 ──────────────────────────────────────────────
        self.tokenizer = AutoTokenizer.from_pretrained(ce_model_name)
        self.ce_backbone = AutoModel.from_pretrained(ce_model_name)

        # ── 상태 경로: MLP 투영 ───────────────────────────────────────────────
        # SPECTER2(768) → CE_DIM(384)
        self.state_proj = nn.Sequential(
            nn.Linear(state_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, CE_DIM),
        )
        # type embedding: profile(0) / in-doc(1)
        self.type_embed = nn.Embedding(2, CE_DIM)

        # ── Cross-attention 1층 ───────────────────────────────────────────────
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=CE_DIM,
            num_heads=attn_heads,
            dropout=dropout,
            batch_first=True,
        )

        # ── Gate (고정값, 학습 안 함) + 잔차 + LN ───────────────────────────────
        # gate_value: 하이퍼파라미터 (default 0.5)
        # 실험 시 0.0(Baseline), 0.3, 0.5, 1.0 등 비교 가능
        self.register_buffer('gate', torch.tensor(gate_value))
        self.ln   = nn.LayerNorm(CE_DIM)

        # ── 출력: 적합도 점수 ─────────────────────────────────────────────────
        self.scorer = nn.Linear(CE_DIM, 1)

    # ── 텍스트 경로 ───────────────────────────────────────────────────────────
    def encode_text(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Returns:
            cls_vec : (batch, CE_DIM)
        """
        out = self.ce_backbone(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0, :]   # [CLS]

    # ── 상태 경로 ─────────────────────────────────────────────────────────────
    def encode_state(
        self,
        state_embeds: torch.Tensor,   # (batch, n_state, STATE_DIM)
        state_types:  torch.Tensor,   # (batch, n_state)
    ) -> torch.Tensor:
        """
        Returns:
            kv_memory : (batch, n_state, CE_DIM)
        """
        proj   = self.state_proj(state_embeds)          # (B, N, CE_DIM)
        t_emb  = self.type_embed(state_types)            # (B, N, CE_DIM)
        return proj + t_emb

    # ── Forward ───────────────────────────────────────────────────────────────
    def forward(
        self,
        input_ids:      torch.Tensor,           # (B, seq)
        attention_mask: torch.Tensor,           # (B, seq)
        state_embeds:   torch.Tensor,           # (B, N, 768)
        state_types:    torch.Tensor,           # (B, N)
        state_mask:     torch.Tensor,           # (B, N) True=유효
    ) -> torch.Tensor:                          # (B,)

        # 텍스트 경로
        cls_vec = self.encode_text(input_ids, attention_mask)   # (B, 384)

        # 상태 경로
        kv = self.encode_state(state_embeds, state_types)       # (B, N, 384)

        # Cross-attention: Q=cls, K=V=kv
        # key_padding_mask: True인 위치를 무시 → state_mask를 반전
        key_padding_mask = ~state_mask   # (B, N)  True=무시

        q = cls_vec.unsqueeze(1)         # (B, 1, 384)
        attn_out, _ = self.cross_attn(
            query=q,
            key=kv,
            value=kv,
            key_padding_mask=key_padding_mask,
        )
        attn_out = attn_out.squeeze(1)   # (B, 384)

        # Gate + 잔차 + LN (gate는 고정 스칼라, 기울기 없음)
        fused = self.ln(cls_vec + self.gate * attn_out)

        # 점수
        score = self.scorer(fused).squeeze(-1)   # (B,)
        return score

    # ── 편의 메서드: 텍스트 토크나이즈 ──────────────────────────────────────
    def tokenize(self, queries: list, candidates: list, max_length: int = 512):
        """
        queries    : list of str  (c_t)
        candidates : list of str  (title + abstract)
        """
        return self.tokenizer(
            queries,
            candidates,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
