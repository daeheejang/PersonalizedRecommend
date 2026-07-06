"""Stage 4 (1차 랭킹) 설정 모듈.

이 파일은 Stage 4 MLP Reranker 의 모든 하이퍼파라미터와 경로 상수를 정의합니다.

학습 명령에서 `--xxx` 인자로 덮어쓰지 않으면 여기 default 값이 사용됩니다.

[데이터 흐름]
  graph/output_graph_stage3.jsonl   ── 입력 (query마다 225 candidates × 13 feature)
            │
            ▼
   ┌─────────────────────────┐
   │   Stage 4 학습 / 추론    │  ← 이 파일이 설정 담당
   └─────────────────────────┘
            │
            ▼
  stage4_reranking/checkpoints/<tag>/best.pt
  stage4_reranking/checkpoints/<tag>/predictions.jsonl
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# ─────────────────────────────────────────────────────────────────────────────
# 경로 상수
# ─────────────────────────────────────────────────────────────────────────────

# 프로젝트 루트 = 이 파일의 부모의 부모
# (stage4_reranking/config.py → stage4_reranking/ → <project root>)
ROOT = Path(__file__).resolve().parents[1]

# 입력 JSONL — graph 모듈이 생성하는 stage4-호환 파일
# 각 줄: {query_id, target_ids, candidates: [{paper_id, is_target, 13 features...}, ...]}
DATA_PATH = ROOT / "graph" / "output_graph_stage3.jsonl"

# 학습/검증/테스트 split 결과 저장 디렉터리
#   stage4_reranking/splits/query_splits_group.json  (group-aware split)
#   stage4_reranking/splits/query_splits_random.json (단순 random split, 옵션)
SPLIT_DIR = Path(__file__).resolve().parent / "splits"

# 학습된 모델 체크포인트 저장 루트
#   stage4_reranking/checkpoints/<tag>/best.pt
CHECKPOINT_ROOT = Path(__file__).resolve().parent / "checkpoints"


# ─────────────────────────────────────────────────────────────────────────────
# Split 비율
# ─────────────────────────────────────────────────────────────────────────────
# group-aware split 시에는 query 가 아니라 source paper 단위로 나눠짐.
# 같은 paper 의 query 들은 모두 같은 split 에 들어감 (data leakage 방지).
TRAIN_RATIO = 0.70
VALID_RATIO = 0.15
TEST_RATIO  = 0.15

SPLIT_SEED  = 42   # split 재현성 보장 (build_splits 의 random shuffle seed)


# ─────────────────────────────────────────────────────────────────────────────
# Feature 명세 — Stage 4 MLP 가 입력으로 받는 13개 feature
# ─────────────────────────────────────────────────────────────────────────────
# 이 순서대로 candidate dict → numpy 벡터로 변환됨 (features.py 참고).
# 순서를 바꾸면 학습된 모델과 호환 안 됨.
FEATURE_NAMES = [
    # ─── Semantic / Embedding 기반 (2개) ───
    "semantic_score",       # FAISS faiss_score (또는 query embedding 과의 cosine)
    "bib_score",            # 사용자 bibliography 임베딩 평균 cosine
    # ─── Graph 구조 기반 (5개) ───
    "graph_score",          # forward/backward citation 누적 점수 (정규화)
    "log_citation_count",   # log1p(citation_count) — 후보의 전반적 인기도
    "recency_score",        # 1/(1 + max(0, 현재년도 - 발행년도))
    "is_reference",         # 후보가 query paper 의 reference 인가 (bool)
    "is_cited_by",          # 후보가 query paper 를 citing 하는가 (bool)
    "log_reference_count",  # log1p(|references(후보)|)
    "log_cited_by_count",   # log1p(|cited_by(후보)|)
    "log_co_citation",      # log1p(|refs(query) ∩ refs(후보)|)
    "inv_graph_distance",   # 1/(1+거리), 거리≤2 / 아니면 0
    # ─── Source flag (2개) ───
    "source_faiss",         # True 면 FAISS retrieval 에서 발굴 (150개)
    "source_graph",         # True 면 Graph expansion 에서 추가 (75개)
]
# 총 13개. is_target 은 여기 없음 (label 로만 쓰임, features.py 참조)

# per-query normalization 시 selectively 정규화할 saturated continuous score 들.
# normalize_mode="selective" 일 때만 사용.
#   - 의미: bib_score 같은 게 query 안에서 너무 비슷한 분포로 saturate 되므로
#           z-score 로 펴주면 학습에 도움
SATURATED_FEATURES = ["semantic_score", "bib_score", "graph_score"]


# ─────────────────────────────────────────────────────────────────────────────
# 평가 지표 K 값
# ─────────────────────────────────────────────────────────────────────────────
# Recall@K — 정답 중 상위 K개에 들어간 비율
RECALL_K_LIST = [5, 10, 25, 50, 100, 150, 225]

# NDCG@K — rank discount 적용한 점수 (보통 top-K가 작을수록 의미 큼)
NDCG_K_LIST = [5, 10, 25]

# MRR (Mean Reciprocal Rank) — 첫 정답의 reciprocal rank.
#   상위 K개 내에서만 검사. 우리는 225 = 전체 후보로 둠.
MRR_K = 225


# ─────────────────────────────────────────────────────────────────────────────
# Type 정의 (mypy / IDE 자동완성용)
# ─────────────────────────────────────────────────────────────────────────────
ModelType = Literal["linear", "mlp"]
NormalizeMode = Literal["none", "all", "selective"]


# ─────────────────────────────────────────────────────────────────────────────
# 학습 설정 dataclass
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class TrainConfig:
    """Stage 4 학습 설정.

    train.py 가 command-line 인자를 받아 이 dataclass 의 default 를 덮어씀.
    """
    # 입력 데이터 경로
    data_path: Path = DATA_PATH

    # ─── 모델 종류 ───
    # "linear" — LinearReranker (13 feature 선형 조합 + bias)
    # "mlp"    — MLPReranker (13 → hidden → hidden/2 → 1 + skip connection)
    model_type: ModelType = "linear"

    # ─── 정규화 전략 (per-query) ───
    # "none"      : 정규화 안 함 (raw feature 값 그대로)
    # "all"       : query 내 모든 feature 를 z-score 정규화
    # "selective" : SATURATED_FEATURES 만 정규화 (다른 건 raw 그대로)
    normalize_mode: NormalizeMode = "all"

    # ─── Training 하이퍼파라미터 ───
    batch_size: int = 32              # query 단위 batch (한 batch = 32 queries × 225 candidates)
    num_workers: int = 0              # DataLoader worker (IterableDataset 라 0 권장)
    lr: float = 1e-3                  # AdamW learning rate
    weight_decay: float = 1e-4        # AdamW weight decay (L2)
    epochs: int = 10                  # 학습 epoch 수
    temperature: float = 1.0          # listwise loss 의 softmax temperature
    pairwise_weight: float = 0.2      # combined loss = listwise + pairwise_weight × pairwise
    max_queries: int | None = None    # 디버그용. None 이면 전체 query 사용

    # ─── MLP 전용 하이퍼파라미터 ───
    hidden_dim: int = 64              # 첫 번째 hidden layer 크기 (두 번째도 동일, skip 위해)
    dropout: float = 0.1              # Dropout 비율 (fc1 ReLU 뒤)

    # ─── Split 옵션 ───
    # True  : source paper 단위로 split (같은 paper 의 query 는 같은 split)
    #         → data leakage 방지. 권장.
    # False : query 단위로 random split
    group_aware_split: bool = True

    # ─── Sweep 모드용 tag ───
    # 설정하면 checkpoint dir 이름이 이 값으로 됨.
    # 예: --tag "mlp_h128_d0.1_e20" → checkpoints/mlp_h128_d0.1_e20/best.pt
    # 설정 안 하면 자동으로 "{model_type}_norm-{normalize_mode}" 사용
    run_tag: str | None = None

    # CUDA 사용 가능하면 cuda, 아니면 cpu
    device: str = "cuda" if __import__("torch").cuda.is_available() else "cpu"

    def checkpoint_dir(self) -> Path:
        """현재 설정에 맞는 checkpoint 디렉터리 경로 반환.

        run_tag 가 있으면 그걸 사용 (sweep 모드).
        없으면 "{model_type}_norm-{normalize_mode}" 형식.

        예시:
          - run_tag="mlp_h128_v2"        → checkpoints/mlp_h128_v2/
          - run_tag=None, model="mlp"    → checkpoints/mlp_norm-all/
          - run_tag=None, model="linear" → checkpoints/linear_norm-all/
        """
        if self.run_tag:
            return CHECKPOINT_ROOT / self.run_tag
        return CHECKPOINT_ROOT / f"{self.model_type}_norm-{self.normalize_mode}"
