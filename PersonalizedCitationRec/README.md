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

### Ablation Results (Recall@10, test set)

| Condition           | Recall@5 | Recall@10 | Recall@20 |
|---------------------|----------|-----------|-----------|
| MLP (Stage 3)       | 0.2186   | 0.2960    | —         |
| CE Baseline         | 0.2344   | 0.3423    | 0.3904    |
| CE + P_u            | 0.2533   | **0.3721**| 0.3951    |
| CE + P_u + Ĉ<t      | TBD      | TBD       | TBD       |

P_u alone yields **+8.7% Recall@10** over the CE baseline.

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
│   ├── model.py                        # PersonalizedCrossEncoder (gate init=0)
│   ├── dataset.py                      # PersonalizedCEDataset + Ĉ<t prefix
│   ├── train.py                        # ListwiseInfoNCE training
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
Gate (init=0):  fused = LN(cls_vec + tanh(gate) * attn_out)
    → Linear → score
```

**Gate init=0 (Flamingo-style):** `tanh(0) = 0` so training starts identical to baseline CE.

### Key Design Choices

- **Author Profile (P_u):** SPECTER2 embeddings of author's past papers (up to 16), fetched from Semantic Scholar API
- **Ĉ<t:** Accumulated citations within the same source paper, ordered by citation appearance (pre-computed prefix)
- **ListwiseInfoNCE:** Softmax CE over 1 positive + 15 negatives per sample
- **Group-aware split:** Papers (not queries) are split 70/15/15 to prevent data leakage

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
    --context-jsonl   data/citation_context_dataset.jsonl \
    --profile-jsonl   data/author_profiles.jsonl \
    --candidates-jsonl data/candidates.jsonl \
    --author-map      data/author_map.json \
    --output-dir      checkpoints/ \
    --epochs          5 \
    --batch-size      4 \
    --device          cuda
```

### 4. Run Ablation Evaluation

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
