# PersonalizedCitationRec

Personalized Local Citation Recommendation pipeline.  
저자 프로필(`P_u`)과 문서 내 누적 인용 상태(`Ĉ<t`)를 활용해 논문 내 빈칸 슬롯에 가장 적절한 참고문헌을 추천한다.

---

## 파이프라인 구조

```
1_retrieval/          SPECTER2 ANN + Semantic Scholar API로 후보 논문 검색
2_graph_expansion/    인용 그래프 기반 후보 확장 및 특성 엔지니어링
3_mlp_reranker/       MLP 1차 재랭킹 (graph feature 기반)
4_cross_encoder/      PersonalizedCrossEncoder 2차 재랭킹  ← 핵심 모델
5_experiment/         전체 파이프라인 실험 스크립트
```

---

## 4_cross_encoder — PersonalizedCrossEncoder

### 모델 구조 (model.py)

| 구성요소 | 세부 내용 |
|---|---|
| Backbone | `cross-encoder/ms-marco-MiniLM-L-6-v2` (MiniLM-L6, 22M) |
| State encoder | SPECTER2 768-dim → Linear(768→512→384) |
| Type embedding | `nn.Embedding(2, 384)` (0=P_u, 1=Ĉ<t) |
| Cross-attention | `nn.MultiheadAttention(384, heads=4)` |
| Gate | 고정 scalar (`register_buffer`, 학습 안 함, 기본값 0.4) |
| Scorer | `nn.Linear(384, 1)` |

```
forward:
  cls_vec = MiniLM([CLS] ctx [SEP] title+abs [SEP])[:, 0, :]  # (B, 384)
  kv      = state_proj(state_embeds) + type_embed(state_types)  # (B, N, 384)
  attn    = CrossAttention(query=cls_vec, key=kv, value=kv)
  fused   = LayerNorm(cls_vec + gate * attn)
  score   = Linear(fused)                                       # (B,)
```

### 주요 하이퍼파라미터

| 파라미터 | 기본값 | 설명 |
|---|---|---|
| `--gate-value` | 0.4 | cross-attn gate 고정값 |
| `--negs` | 15 | negative 수 (배치 크기 = 1+15=16) |
| `--lr` | 2e-5 | AdamW |
| `--epochs` | 10 | 총 에폭 |
| `--max-profile` | 16 | P_u 최대 논문 수 |
| `--ss-start/end` | 3/8 | Scheduled sampling 구간 |

### 학습

```bash
cd 4_cross_encoder
bash train.sh          # 기본 설정으로 학습

# 직접 실행 예시
python train.py \
    --context-jsonl    ../../5.CitationContext/citation_context_dataset.jsonl \
    --profile-jsonl    ../../6.AuthorProfile/author_profiles.jsonl \
    --candidates-jsonl ../../archive3/candidates.jsonl \
    --author-map       ../../6.AuthorProfile/author_map.json \
    --output-dir       checkpoints_gate04_neg15 \
    --negs 15 --gate-value 0.4 --epochs 10 --device cuda
```

데이터 분할: source_paper_id 단위 group-aware 70/15/15 분할  
손실: ListwiseInfoNCE (positive-first, temperature=1.0)  
LR 스케줄: 1-epoch warmup → cosine decay  
체크포인트: `epoch_XX.pt` + `best.pt` (val loss 기준)

### 평가

0안(GT Ĉ<t) vs 1안(pred Ĉ<t) 동시 비교:

```bash
python eval_ce_compare.py \
    --checkpoint   checkpoints_gate04_neg15/epoch_10.pt \
    --step3-jsonl  ../../data/step3_test_top90.jsonl \
    --candidates-jsonl ../../archive3/candidates.jsonl \
    --profile-jsonl    ../../6.AuthorProfile/author_profiles.jsonl \
    --author-map       ../../6.AuthorProfile/author_map.json \
    --gate-value 0.4 \
    --max-profile 16
```

출력 지표: R@1/5/10/20, MRR@1/5/10/20, NDCG@1/5/10/20  
gold가 후보 풀에 없는 슬롯: 0으로 카운트 (skip 없음)

---

## 데이터 형식

### citation_context_dataset.jsonl
```json
{
  "source_paper_id": "...",
  "context_text": "... [CITATION] ...",
  "cited_paper_id": "...",
  "citation_part_index": 0,
  "usable_for_training": true
}
```

### author_profiles.jsonl
```json
{
  "author_id": "...",
  "papers": [{"paper_id": "...", "title": "...", "abstract": "...", "year": 2023}]
}
```

### candidates.jsonl
```json
{"paper_id": "...", "title": "...", "abstract": "..."}
```

### author_map.json
```json
{"source_paper_id": "author_id", ...}
```

---

## 의존성

```
torch>=2.0
transformers>=4.40
numpy
tqdm
```

SPECTER2 모델: `allenai/specter2_base` (HuggingFace에서 자동 다운로드)  
CE Backbone: `cross-encoder/ms-marco-MiniLM-L-6-v2`

---

## 핵심 설계 선택

- **Query-side personalization**: 저자의 과거 논문(P_u)을 state로 입력해 개인화
- **Sequential in-doc state**: 슬롯 t 이전에 인용된 논문 누적(Ĉ<t)으로 문서 맥락 반영
- **Fixed gate**: gate는 학습하지 않고 고정값(0.4) 사용 — 안정적 학습
- **Scheduled sampling**: 학습 후반부에 예측값으로 Ĉ<t 교체 → 추론 조건과 가깝게
- **Group-aware split**: 동일 논문의 슬롯이 train/val/test에 분산되지 않도록 보장
