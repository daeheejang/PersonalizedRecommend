# CLAUDE.md — 누적 인용 이력(Ĉ<t) 구현 인수인계

브랜치: `feature/indoc-history-v2`
작성 시점 기준 최신 커밋 위에 아래 2개 파일만 수정된 상태 (커밋 전, working tree 변경).

---

## 1. 구현 목적

현재 citation part 이전에 등장한 인용 논문들을 누적해 Cross-Encoder와 (예정된) Graph
Expansion에 활용하는 기능입니다.

- 학습 시 ground-truth history 사용
- 평가 시 oracle history 사용 (**평가 코드는 아직 미구현 — 5절 참고**)
- 현재 및 미래 citation은 history에 포함하지 않음 (leakage 방지)
- 목표 최대 누적 개수는 20개 (**현재 코드는 아직 8개 — 3절/5절 참고, 완료 아님**)

---

## 2. 수정한 파일

- `PersonalizedCitationRec/1_retrieval/build_context_from_eval.py`
- `PersonalizedCitationRec/4_cross_encoder/dataset.py`

다른 파일(`model.py`, `train.py`, `eval.py`, `5_experiment/*`, `2_graph_expansion/*`,
`3_mlp_reranker/*`)은 이번 작업에서 손대지 않았습니다.

---

## 3. 현재 구현 완료 내용

### 전처리 (`build_context_from_eval.py`)

- `[CITE:A, B, C]` 형태의 다중 인용 marker 처리 (기존 정규식은 콤마를 못 읽어 다중
  인용을 통째로 누락하던 버그를 수정)
- marker 하나 = citation part 하나로 유지 (여러 row로 쪼개지 않음)
- marker 내부 논문 ID 전체를 `cited_paper_ids`에 원본 순서 그대로 저장
- candidates 풀에 존재하는 ID만 `cited_paper_ids_in_candidates`로 별도 필터링
- 후보 중 대표 논문 1개를 SHA-256 기반으로 고정 선택 (`representative_cited_paper_id`,
  실행할 때마다 동일한 결과 재현됨, 내장 `hash()`는 사용하지 않음)
- 후보가 하나도 없는 citation part는 삭제하지 않고 `usable_for_training=false`로 보존
- 기존 단수 필드 `cited_paper_id`는 대표 논문 id를 미러링(없으면 `null`)해 구형 코드
  호환 유지

### Dataset (`4_cross_encoder/dataset.py`)

- `usable_for_training=true`인 citation part만 학습 sample로 사용 (`self.contexts`)
- source paper별로 이전 usable citation part의 대표 논문을 등장 순서대로 누적
  (`_indoc_prefix`)
- 현재 citation을 history에 추가하기 **전에** snapshot을 저장해 self/future leakage
  방지
- 같은 논문이 여러 citation part에서 반복 인용돼도 dedup하지 않고 그대로 누적
- `citation_part_index`가 감소하는 입력을 감지하면 `ValueError` 발생
- 구형 JSONL(위 신규 필드가 없는 경우)은 `cited_paper_id` 단일 필드로 fallback해
  기존과 동일하게 동작
- 누적된 history(`gt_indoc`)는 `_get_state()`를 거쳐 `TYPE_INDOC` 임베딩으로
  Cross-Encoder의 cross-attention 입력(K/V)에 연결됨

**현재 `MAX_INDOC = 8`** (`dataset.py` 39번째 줄) — 목표인 20개로 아직 변경되지
않았습니다. `_indoc_prefix` 자체는 전체 이력을 다 담고 있지만, 모델에 실제로
들어가는 건 `gt_indoc[:MAX_INDOC]`, 즉 **앞쪽(가장 오래된) 8개**뿐입니다(최근 8개가
아님). history가 8개를 넘는 논문에서는 최근 인용 다수가 모델에 반영되지 않는 것을
실제 데이터로 확인했습니다(5절 참고).

---

## 4. 테스트 결과

`archive5`의 실제 `eval_dataset.json` / `candidates.jsonl`에서 source paper 6편을
뽑아 저장소 밖 임시 디렉터리에서 통합 테스트 완료 (원본 데이터/저장소는 미수정):

- citation marker 218개 → context row 218개 (손실 없음)
- 다중 인용 row 66개 정상 보존 (분리 안 됨)
- usable sample 117개 / unusable 101개
- 대표 논문 선택 재현성 확인 (동일 입력 2회 실행 → 완전히 동일한 결과)
- `_indoc_prefix`가 "같은 논문의 더 이른 usable citation part 대표만, 순서 그대로"
  담고 있음을 117개 row 전수 검증 통과 (self/future leakage 없음)
- source paper 간 history 혼합 없음
- 반복 인용이 dedup 없이 그대로 누적되는 것을 실제 데이터로 확인

미실행: 전체 데이터(16,776편) 기준 전처리·학습·평가는 아직 돌리지 않았습니다.

---

## 5. 남은 작업

- `MAX_INDOC`을 8 → 20으로 변경
- 20개 초과 시 **최근 20개**(`[-20:]`) 또는 **오래된 20개**(`[:20]`, 현재 방식)
  중 어떤 방향을 쓸지 확인 필요 — 현재 코드(`gt_indoc[:MAX_INDOC]`)는 오래된
  쪽을 취하는 구조라 이 부분 결정 후 반영해야 함
- history를 Graph Expansion seed로 추가 (`2_graph_expansion/` 연결, 아직 미착수)
- history 논문을 최종 MLP 후보(`3_mlp_reranker/`)에도 포함
- 최종 unique 후보 수를 225개로 고정 — 확정된 방식:

  ```text
  FAISS 후보 150개
  + FAISS와 중복되지 않는 history 후보 h개
  + graph 후보 (75-h)개
  = 최종 unique 후보 225개
  ```

  - history는 최대 20개
  - 모델 입력(Cross-Encoder의 `_indoc_prefix`)에는 반복 인용 중복을 그대로 유지
  - Graph seed와 최종 후보 구성에서는 paper ID 기준 **중복 제거**
  - 현재 및 미래 citation은 seed와 후보에 포함하지 않음

- citation part 단위 oracle history 평가 구현 — `4_cross_encoder/eval.py`와
  `5_experiment/stage4_ce_ablation.py`는 아직 논문 단위 평가이며 `previous_citations`/
  대표 논문 히스토리를 전혀 사용하지 않음(이번 작업 범위 밖, 손대지 않음)
- 실제 데이터 전체 학습 및 성능 평가

---

## 6. Git 주의사항

- `PersonalizedCitationRec/archive5/`, `PersonalizedCitationRec/archive5.zip`은
  커밋하지 말 것 (원본 대용량 데이터, untracked 상태 유지)
- `git add .` 금지 — 파일명을 명시해서 add할 것
- push는 사용자 승인 전까지 하지 않음
