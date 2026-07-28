# PersonalizedCitationRec

**Personalized Citation Recommendation** — WSDM 2027 submission pipeline.

Proposes a 4-stage cascade that integrates **author profiles (P_u)** and **accumulated in-document citations (Ĉ<t)** into a cross-encoder re-ranker via gated cross-attention.

---

## Pipeline Overview

```
Query (paper abstract + citation context)
        │
        ▼  Stage 1 — FAISS Retrieval (top-150)
        │   semantic_scholar_retrieval.py
        │   fetch_author_profiles.py
        │
        ▼  Stage 2 — Graph Expansion (150 → 225)
        │   graph_expansion.py  +  graph_loader.py
        │
        ▼  Stage 3 — MLP 1st-stage Ranking (225 → 30)
        │   3_mlp_reranker/  (13 features, listwise + pairwise loss)
        │
        ▼  Stage 4 — Personalized Cross-Encoder Re-rank (top-30)
            4_cross_encoder/  (MiniLM-L6 + cross-attention gate)
```

---

## Directory Structure

```
PersonalizedCitationRec/
├── 1_retrieval/
│   ├── semantic_scholar_retrieval.py   # S2 API retrieval client
│   ├── build_context_from_eval.py      # Citation context extraction (70/15/15 split)
│   └── fetch_author_profiles.py        # Author profile collection via S2 API
│
├── 2_graph_expansion/
│   ├── types.py                        # Data types (RetrievalHit, CitationGraph, ...)
│   ├── graph_expansion.py              # Forward/backward citation graph expansion
│   └── graph_loader.py                 # citation_graph.zip loader
│
├── 3_mlp_reranker/
│   ├── model.py                        # LinearReranker / MLPReranker (skip connection)
│   ├── config.py                       # 13 feature names, hyperparameters
│   ├── features.py                     # candidate dict → feature vector
│   ├── dataset.py                      # IterableDataset for streaming JSONL
│   ├── loss.py                         # Listwise + Pairwise combined loss
│   ├── metrics.py                      # Recall@K, NDCG@K, MRR
│   ├── splits.py                       # Group-aware train/val/test split
│   ├── train.py                        # Training entry point
│   └── save_predictions.py             # Generate predictions.jsonl for Stage 4
│
├── 4_cross_encoder/
│   ├── model.py                        # PersonalizedCrossEncoder (fixed gate scalar)
│   ├── dataset.py                      # PersonalizedCEDataset + Ĉ<t prefix (P_u 시간순 필터링)
│   ├── train.py                        # ListwiseInfoNCE training, group_aware_split
│   ├── eval_ce.py                      # 평가 — oracle Ĉ<t (gold 누적)
│   ├── eval_ce_pred.py                 # 평가 — pred Ĉ<t (실제 추론 시나리오)
│   ├── infer.py                        # Inference API
│   └── eval.py                         # Recall@K / MRR / NDCG evaluation
│
└── 5_experiment/
    ├── stage1_retrieve.py              # FAISS retrieval pipeline
    ├── stage2_graph.py                 # Graph expansion pipeline
    ├── stage3_rank.py                  # MLP 1st-stage ranking → top-30
    ├── stage4_ce_ablation.py           # 3-way CE ablation (Baseline / +P_u / +P_u+Ĉ<t)
    └── stage5_eval.py                  # Final metric aggregation and report
```

---

## Model Architecture

### PersonalizedCrossEncoder (`4_cross_encoder/model.py`)

```
[CLS] c_t [SEP] candidate_title+abstract [SEP]
    → MiniLM-L6-v2 (384-dim) → cls_vec

P_u (author past papers, SPECTER2 768-dim)
Ĉ<t (accumulated in-doc citations, SPECTER2 768-dim)
    → MLP projection (768 → 384) + type embedding → kv_memory

Cross-Attention: Q=cls_vec, K/V=kv_memory
Gate (fixed):   fused = LN(cls_vec + gate * attn_out)
    → Linear → score
```

**Gate (고정 스칼라):** 학습되지 않는 buffer로 등록. `--gate-value` 인자로 지정 (default 0.5). gate ablation 실험 대상.

### Key Design Choices

- **Author Profile (P_u):** SPECTER2 embeddings of author's past papers (up to 16), fetched from Semantic Scholar API
- **Ĉ<t:** Accumulated citations within the same source paper, ordered by citation appearance (pre-computed prefix)
- **ListwiseInfoNCE:** Softmax CE over 1 positive + 15 negatives per sample
- **Group-aware split:** Papers (not queries) are split 70/15/15 to prevent data leakage

---

## 데이터 분할 (Train / Val / Test Split)

### Group-aware Split (paper_id 단위)

단순 랜덤 분할을 사용하면 동일한 source paper의 여러 citation slot이 train/test에 동시에 들어가 데이터 누수가 발생할 수 있다. 이를 방지하기 위해 **paper_id 단위**로 분할한다.

- 전체 source paper를 랜덤 셔플 후 **70 / 15 / 15** 비율로 분할
- 동일 source paper의 모든 citation slot은 반드시 같은 split에 들어감
- seed=42 고정으로 재현 가능

```
전체 논문 N개
  └── train: N × 0.70
  └── val:   N × 0.15
  └── test:  N × 0.15

각 논문의 citation slot 전체가 해당 split에 포함됨
```

학습 완료 후 `test_paper_ids.json`이 checkpoint 폴더에 저장되며, 평가 시 test set 논문만 필터링하는 데 사용된다.

---

## 학습 방법

### 손실 함수: ListwiseInfoNCE

각 샘플은 **1개의 positive + K-1개의 negative**로 구성되며 (default K=16, negs=15), softmax cross-entropy를 적용한다.

```
logits = scores.view(B, K) / temperature   # (B, K)
loss   = CrossEntropy(logits, label=0)      # positive는 항상 0번 인덱스
```

- temperature=1.0 (기본값)
- negative는 전체 candidate pool에서 랜덤 샘플링 (positive 제외)

### LR 스케줄

1 epoch warmup 후 cosine decay:

```
step < warmup:  lr = lr_base × (step / warmup_steps)
step ≥ warmup:  lr = lr_base × 0.5 × (1 + cos(π × progress))
```

### Scheduled Sampling

학습 후반부로 갈수록 Ĉ<t를 ground-truth에서 모델 예측으로 교체하는 비율을 높인다. 이는 학습(gold Ĉ<t)과 추론(예측 Ĉ<t) 간의 분포 차이를 줄이기 위한 기법이다.

```
epoch < ss_start:  p_use_pred = 0.0         (gold만 사용)
ss_start ≤ epoch < ss_end:  선형 증가
epoch ≥ ss_end:    p_use_pred = ss_max_ratio
```

기본값: `--ss-start 3 --ss-end 8 --ss-max-ratio 0.5`

### NaN 처리

학습 중 loss 또는 gradient에 NaN이 발생하면 해당 배치를 자동으로 스킵하고 계속 진행한다.

### 체크포인트

- 매 epoch 종료 시 `epoch_XX.pt` 저장
- validation loss 기준 best 모델은 `best.pt`로 별도 저장
- 체크포인트 내용: `{epoch, model, optimizer, val_loss, gate_value}`

---

## 평가 방법

### 평가 데이터

Stage 3 (MLP Reranker)가 출력한 `step3_top30.jsonl`을 입력으로 사용한다. 각 슬롯마다 top-30 후보가 주어지며, CE는 이를 재스코어링한다.

gold 논문이 top-30 안에 없는 슬롯은 CE 재스코어링이 불가능하므로 평가에서 제외(skipped)된다.

### 평가 지표

- **Recall@K** (K=1, 5, 10, 20): gold 논문이 상위 K개 안에 있으면 hit
- **MRR** (Mean Reciprocal Rank): gold 논문의 순위 역수 평균

### 두 가지 평가 모드

**1. Oracle Ĉ<t (`eval_ce.py`) — 상한선**

이전 슬롯의 정답(gold) 논문을 Ĉ<t로 누적. 실제 추론에서는 불가능한 정보를 사용하므로 성능 상한선을 측정한다.

```
slot 1 → gold_1을 Ĉ<t에 추가
slot 2 → [gold_1]을 Ĉ<t로 사용, 예측 후 gold_2 추가
slot 3 → [gold_1, gold_2]를 Ĉ<t로 사용, ...
```

**2. Pred Ĉ<t (`eval_ce_pred.py`) — 실제 추론 시나리오**

이전 슬롯의 모델 예측 top-1을 Ĉ<t로 누적. 실제 inference와 동일한 조건.

```
slot 1 → pred_1(모델 top-1)을 Ĉ<t에 추가
slot 2 → [pred_1]을 Ĉ<t로 사용, 예측 후 pred_2 추가
slot 3 → [pred_1, pred_2]를 Ĉ<t로 사용, ...
```

gold가 top-30 밖인 스킵 슬롯은 step3 top-1을 fallback으로 Ĉ<t에 추가한다.

결과는 각각 `eval_result.json`, `eval_result_pred.json`으로 저장된다.

---

## Quick Start

### 1. Collect Author Profiles

```bash
python 1_retrieval/fetch_author_profiles.py \
    --context-jsonl data/citation_context_dataset.jsonl \
    --output-jsonl  data/author_profiles.jsonl \
    --api-key       $S2_API_KEY \
    --rps           9
```

### 2. Build Citation Context Dataset

```bash
python 1_retrieval/build_context_from_eval.py \
    --eval-json      data/eval_dataset.json \
    --candidates-jsonl data/candidates.jsonl \
    --output-jsonl   data/citation_context_dataset.jsonl \
    --train-ratio    0.70 \
    --val-ratio      0.15
```

### 3. Train Cross-Encoder

```bash
python 4_cross_encoder/train.py \
    --context-jsonl    data/citation_context_dataset.jsonl \
    --profile-jsonl    data/author_profiles.jsonl \
    --candidates-jsonl data/candidates.jsonl \
    --author-map       data/author_map.json \
    --output-dir       checkpoints/ \
    --gate-value       0.4 \
    --epochs           10 \
    --batch-size       4 \
    --negs             15 \
    --lr               2e-5 \
    --device           cuda
```

### 4. Evaluate

```bash
# Oracle Ĉ<t (상한선)
python 4_cross_encoder/eval_ce.py \
    --checkpoint       checkpoints/best.pt \
    --step3-jsonl      results/step3_top30.jsonl \
    --candidates-jsonl data/candidates.jsonl \
    --profile-jsonl    data/author_profiles.jsonl \
    --author-map       data/author_map.json \
    --gate-value 0.4 --device cuda

# 실제 추론 시나리오 (예측 Ĉ<t)
python 4_cross_encoder/eval_ce_pred.py \
    --checkpoint       checkpoints/best.pt \
    --step3-jsonl      results/step3_top30.jsonl \
    --candidates-jsonl data/candidates.jsonl \
    --profile-jsonl    data/author_profiles.jsonl \
    --author-map       data/author_map.json \
    --gate-value 0.4 --device cuda
```

### 5. Run Full Ablation Evaluation

```bash
python 5_experiment/stage4_ce_ablation.py \
    --input           results/step3_top30.jsonl \
    --eval-json       data/eval_dataset.json \
    --checkpoint      checkpoints/best.pt \
    --candidates-jsonl data/candidates.jsonl \
    --profile-jsonl   data/author_profiles.jsonl \
    --author-map      data/author_map.json \
    --top-k 5 10 20 \
    --device cuda
```

---

## Requirements

```
torch>=2.0
transformers>=4.35
faiss-gpu (or faiss-cpu)
numpy>=1.24
tqdm
```

---

## Citation

> To be submitted to WSDM 2027.
