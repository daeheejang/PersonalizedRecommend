"""
model.py — 개인화 Cross-Encoder (v2, key-only attention)

구조:
  Query 경로
    c_t 단독 → MiniLM-L6 → [CLS] → Q (dim=384)

  Key 경로 (논문마다 1 slot, 임베딩 합치지 않음)
    각 논문 SPECTER2 (768) + type embed → concat → key_proj → K_j
    type: 0=profile  1=in-doc  2=candidate

  Scoring (V 없음)
    state_logits_i = Q · K_i        (profile / in-doc)
    cand_logit     = Q · K_cand     (후보 논문)
    score = Linear([cand_logit, state_logits...])
"""

import math
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel


# ── 상수 ──────────────────────────────────────────────────────────────────────
CE_MODEL   = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CE_DIM     = 384      # MiniLM-L6 hidden size
STATE_DIM  = 768      # SPECTER2 임베딩 차원
TYPE_PROFILE   = 0
TYPE_INDOC     = 1
TYPE_CANDIDATE = 2


class PersonalizedCrossEncoder(nn.Module):
    """
    개인화 Cross-Encoder (key-only attention).

    forward() 입력:
        query_input_ids, query_attention_mask : query c_t 토큰 (batch, seq_len)
        state_embeds               : 상태 임베딩 (batch, n_state, STATE_DIM)
        state_types                : 타입 레이블 (batch, n_state)  0=profile 1=in-doc
        state_mask                 : 유효 상태 마스크 (batch, n_state) True=유효
        candidate_embeds           : 후보 SPECTER2 (batch, STATE_DIM)

    forward() 출력:
        scores : (batch,) 각 후보의 적합도 점수
    """

    def __init__(
        self,
        ce_model_name: str = CE_MODEL,
        state_dim: int = STATE_DIM,
        mlp_hidden: int = 256,
        max_state: int = 24,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ce_dim = CE_DIM
        self.max_state = max_state

        # ── Query: c_t 단독 인코딩 ────────────────────────────────────────────
        self.tokenizer = AutoTokenizer.from_pretrained(ce_model_name)
        self.ce_backbone = AutoModel.from_pretrained(ce_model_name)
        self.q_proj = nn.Linear(CE_DIM, CE_DIM)

        # ── Key: 논문마다 독립 key (concat → project, 합치지 않음) ─────────────
        self.type_embed = nn.Embedding(3, CE_DIM)   # profile / in-doc / candidate
        self.key_proj = nn.Sequential(
            nn.Linear(state_dim + CE_DIM, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, CE_DIM),
        )

        # ── Score: 후보 key logit + state key logits (V aggregation 없음) ───
        self.scorer = nn.Linear(1 + max_state, 1)

    # ── Query ─────────────────────────────────────────────────────────────────
    def encode_query(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Returns q_vec : (batch, CE_DIM)"""
        out = self.ce_backbone(input_ids=input_ids, attention_mask=attention_mask)
        cls_vec = out.last_hidden_state[:, 0, :]
        return self.q_proj(cls_vec)

    # ── Key (논문 1편 = key 1개) ──────────────────────────────────────────────
    def encode_paper_keys(
        self,
        paper_embeds: torch.Tensor,   # (..., STATE_DIM)
        paper_types:  torch.Tensor,   # (...,)
    ) -> torch.Tensor:
        """Returns key vectors with same leading shape as paper_embeds + (CE_DIM,)"""
        type_emb = self.type_embed(paper_types)
        x = torch.cat([paper_embeds, type_emb], dim=-1)
        return self.key_proj(x)

    def _key_logits(
        self,
        q: torch.Tensor,              # (B, CE_DIM)
        keys: torch.Tensor,           # (B, M, CE_DIM)
    ) -> torch.Tensor:
        scale = math.sqrt(self.ce_dim)
        return torch.bmm(q.unsqueeze(1), keys.transpose(1, 2)).squeeze(1) / scale

    # ── Forward ───────────────────────────────────────────────────────────────
    def forward(
        self,
        query_input_ids:      torch.Tensor,     # (B, seq)
        query_attention_mask: torch.Tensor,     # (B, seq)
        state_embeds:         torch.Tensor,     # (B, N, 768)
        state_types:          torch.Tensor,     # (B, N)
        state_mask:           torch.Tensor,     # (B, N) True=유효
        candidate_embeds:     torch.Tensor,     # (B, 768)
    ) -> torch.Tensor:                          # (B,)

        q = self.encode_query(query_input_ids, query_attention_mask)   # (B, 384)

        state_keys = self.encode_paper_keys(state_embeds, state_types)   # (B, N, 384)
        state_logits = self._key_logits(q, state_keys)                   # (B, N)
        state_logits = state_logits.masked_fill(~state_mask, 0.0)

        cand_type = torch.full(
            (candidate_embeds.shape[0],),
            TYPE_CANDIDATE,
            dtype=torch.long,
            device=candidate_embeds.device,
        )
        cand_key = self.encode_paper_keys(candidate_embeds, cand_type)   # (B, 384)
        cand_logit = (q * cand_key).sum(-1) / math.sqrt(self.ce_dim)     # (B,)

        # 논문별 key attention logit → scorer (후보 logit + state logit 각각)
        n_state = state_logits.shape[1]
        if n_state < self.max_state:
            pad = self.max_state - n_state
            state_logits = torch.nn.functional.pad(state_logits, (0, pad))
        elif n_state > self.max_state:
            state_logits = state_logits[:, : self.max_state]

        features = torch.cat([cand_logit.unsqueeze(-1), state_logits], dim=-1)
        score = self.scorer(features).squeeze(-1)
        return score

    # ── 편의 메서드 ───────────────────────────────────────────────────────────
    def tokenize_query(self, queries: list, max_length: int = 256):
        """c_t 단독 토크나이즈 (후보와 합치지 않음)"""
        return self.tokenizer(
            queries,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

    def tokenize(self, queries: list, candidates: list, max_length: int = 512):
        """하위 호환용 (query-only로 위임)"""
        return self.tokenize_query(queries, max_length=max_length)
