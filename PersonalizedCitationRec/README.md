# Personalized Citation Recommendation

Personalized citation recommendation system using a Cross-Encoder re-ranker with author profile (P_u) and in-document citation context (Ĉ<t).

Targeting **WSDM 2027**.

---

## Overview

Two key additions over a standard Cross-Encoder baseline:

1. **Author Profile (P_u)** — Past papers by the writing author, embedded with SPECTER2 and fused into the Cross-Encoder via cross-attention.
2. **Sequential Citation Context (Ĉ<t)** — Citations accumulated so far in the document, also embedded and fused to capture intra-document coherence.

Both signals are injected through a gated cross-attention layer (Flamingo-style gate initialized to 0), so the model degrades gracefully to a standard CE when no context is available.

---

## Architecture

```
Query (c_t) + Candidate (title + abstract)
        ↓
   MiniLM-L6 Cross-Encoder
        ↓
     [CLS] vector (384-dim)
        ↓  Q
   Cross-Attention  ←  K/V: [P_u papers | Ĉ<t papers]  (SPECTER2, 768-dim → MLP → 384-dim)
        ↓
   Gate (tanh, init=0) + Residual + LayerNorm
        ↓
   Linear → score
```

**Training loss**: ListwiseInfoNCE — softmax cross-entropy over (1 pos + K neg) pool per query.

**Scheduled Sampling**: gradually replaces ground-truth Ĉ<t with model predictions to reduce exposure bias.

---

## Pipeline

```
eval_dataset.json
      │
      ▼
1. build_context.py        → citation_context_dataset.jsonl  (207k train / 16k test)
      │
      ▼
2. build_profiles.py       → author_profiles.jsonl + author_map.json
      │
      ▼
3. train.py                → checkpoints/best.pt
      │
      ├── eval.py          → single-condition evaluation
      └── run_ablation.py  → 3-way ablation table
```

---

## Setup

```bash
pip install torch transformers faiss-cpu tqdm numpy
```

GPU 환경에서는 `faiss-cpu` 대신 `faiss-gpu` 권장.

---

## Step 1 — Build Citation Context Dataset

```bash
python build_context.py \
    --eval-json data/eval_dataset.json \
    --candidates-jsonl data/candidates.jsonl \
    --output-jsonl data/citation_context_dataset.jsonl \
    --context-window 300
```

`eval_dataset.json`의 `full_text`에서 `[CITE:paper_id]` 패턴을 찾아 인용 문맥을 추출한다. 90/10 train/test split.

---

## Step 2 — Build Author Profiles

```bash
python build_profiles.py \
    --context-jsonl data/citation_context_dataset.jsonl \
    --output-jsonl data/author_profiles.jsonl \
    --author-map data/author_map.json \
    --api-key YOUR_S2_API_KEY \
    --rps 0.8
```

Semantic Scholar API를 통해 source paper의 저자 과거 논문을 수집한다. 중단 후 재실행 시 체크포인트에서 이어서 진행된다.

**Author Weighting**: 1저자 weight=1, 2저자=0.5, 3저자=0.33 ... (1/rank) 가중 평균으로 P_u 구성 (dataset.py 내 구현).

---

## Step 3 — Train

```bash
python train.py \
    --context-jsonl data/citation_context_dataset.jsonl \
    --profile-jsonl data/author_profiles.jsonl \
    --candidates-jsonl data/candidates.jsonl \
    --author-map data/author_map.json \
    --output-dir checkpoints \
    --epochs 10 \
    --batch-size 4 \
    --negs 15 \
    --lr 2e-5 \
    --device cuda
```

주요 인자:

| 인자 | 기본값 | 설명 |
|------|--------|------|
| `--negs` | 15 | negative 수 (배치 크기 = 1 + negs) |
| `--ss-start` | 3 | Scheduled Sampling 시작 에폭 |
| `--ss-end` | 8 | Scheduled Sampling 최대 비율 도달 에폭 |
| `--ss-max-ratio` | 0.5 | 최대 p_use_pred |
| `--resume` | None | 체크포인트 경로 (이어서 학습) |

---

## Step 4 — Evaluate (단일 조건)

```bash
python eval.py \
    --checkpoint checkpoints/best.pt \
    --eval-json data/eval_dataset.json \
    --candidates-jsonl data/candidates.jsonl \
    --profile-jsonl data/author_profiles.jsonl \
    --author-map data/author_map.json \
    --faiss-index data/candidates.index \
    --id-mapping data/id_mapping.pkl \
    --top-k 5 10 20 \
    --device cuda
```

---

## Step 5 — Ablation Experiment (3-way)

```bash
python run_ablation.py \
    --checkpoint checkpoints/best.pt \
    --eval-json data/eval_dataset.json \
    --candidates-jsonl data/candidates.jsonl \
    --profile-jsonl data/author_profiles.jsonl \
    --author-map data/author_map.json \
    --faiss-index data/candidates.index \
    --id-mapping data/id_mapping.pkl \
    --top-k 5 10 20 \
    --output-json results/ablation_results.json \
    --device cuda
```

세 조건을 순서대로 실행하고 비교표를 출력한다:

| Condition | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | MRR |
|-----------|----------|-----------|--------|---------|-----|
| Baseline  | — | — | — | — | — |
| +P_u | — | — | — | — | — |
| +P_u+Ĉ<t | — | — | — | — | — |

---

## File Structure

```
PersonalizedCitationRec/
├── build_context.py      # Step 1: citation context dataset 구축
├── build_profiles.py     # Step 2: author profile 수집 (S2AG API)
├── model.py              # PersonalizedCrossEncoder 모델 정의
├── dataset.py            # PersonalizedCEDataset + SPECTER2 인코더
├── train.py              # ListwiseInfoNCE 학습 루프
├── eval.py               # Recall@K / NDCG@K / MRR 평가
├── infer.py              # 추론 인터페이스
└── run_ablation.py       # 3-way ablation 실험
```

---

## Key Design Choices

- **Gate init=0**: 학습 초반에는 순수 CE와 동일하게 동작하다가 P_u / Ĉ<t가 유효할 때 gate가 열리도록 학습됨 (Flamingo 방식).
- **FAISS pre-filter**: 500k 후보 전체 CE scoring 대신 SPECTER2 ANN으로 1000개 pre-filter 후 CE re-rank.
- **Cold start**: author profile이 없는 경우 state_mask=False로 cross-attention이 자동으로 무시됨.
- **Temporal leakage 방지**: build_profiles.py에서 논문 작성 시점 이후 논문은 P_u에서 제외 필요 (TODO).
