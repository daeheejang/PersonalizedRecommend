"""Stage 4 데이터 분리 — Train / Valid / Test split.

[핵심: Group-aware split]
    같은 source paper 의 query 들은 무조건 같은 split 에 묶음.
    이유 — data leakage 방지:
      - 한 paper 의 cite #02 가 train, cite #03 이 test 에 들어가면
      - 모델이 paper-level 패턴을 학습으로 본 셈이라 test 정확도가 부풀려짐
      - paper 단위 셔플 → 한 paper 의 모든 cite 가 같은 split

[저장 파일]
    splits/query_splits_group.json   ← group-aware split (권장, default)
    splits/query_splits_random.json  ← query 단위 random split (옵션)

    {
      "train": ["arxiv_xxx_00", "arxiv_xxx_01", "arxiv_yyy_00", ...],
      "valid": [...],
      "test":  [...]
    }

[Stage 5 와 공유]
    pair_builder.py / evaluate_cascade.py 도 같은 함수 (load_splits) 호출 →
    Stage 4 와 Stage 5 가 동일한 split 사용 (정합성 보장)
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from .config import (
    DATA_PATH,
    SPLIT_DIR,
    SPLIT_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VALID_RATIO,
)


def _safe_load_line(line: str) -> Optional[dict]:
    """JSONL 한 줄 안전하게 파싱. 깨진 줄은 None."""
    line = line.strip()
    if not line:
        return None
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None


def _source_paper_id(query_id: str) -> str:
    """query_id 의 끝 '_NN' (cite index) 부분 제거 → source paper_id.

    예시:
        'arxiv_2605.06289_02' → 'arxiv_2605.06289'
        's2_xxx_yyy_03'       → 's2_xxx_yyy'

    rsplit("_", 1): 오른쪽에서 가장 가까운 '_' 한 번만 split.
    paper_id 자체에 '_' 있어도 마지막 cite index 만 떨어짐.
    """
    return query_id.rsplit("_", 1)[0]


def _collect_query_ids(data_path: Path) -> List[str]:
    """JSONL 전체 순회하며 모든 query_id 수집.

    중복 없이 등장 순서대로 (보통 JSONL 한 줄 = 한 query).
    """
    ids: List[str] = []
    skipped = 0
    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = _safe_load_line(line)
            if rec is None:
                skipped += 1
                continue
            ids.append(rec["query_id"])
    if skipped:
        print(f"Warning: skipped {skipped} malformed JSONL line(s) in {data_path}")
    return ids


def _split_filename(group_aware: bool) -> str:
    """split 모드별 파일명 분리 (혼동 방지)."""
    return "query_splits_group.json" if group_aware else "query_splits_random.json"


def build_splits(
    data_path: Path = DATA_PATH,
    force: bool = False,
    group_aware: bool = True,
) -> Dict[str, Set[str]]:
    """Train/Valid/Test split 생성.

    [동작]
    1. data_path (JSONL) 의 모든 query_id 수집
    2. group_aware=True 면 source paper 단위로 그룹핑
    3. paper(또는 query) 리스트를 SPLIT_SEED 로 셔플
    4. TRAIN_RATIO / VALID_RATIO 로 slice
    5. JSON 파일로 저장 (다음 호출엔 cache 로 사용)

    Args:
        data_path  : 입력 JSONL (보통 graph/output_graph_stage3.jsonl)
        force      : True 면 기존 파일 무시하고 새로 만듦
        group_aware: True (default) — paper 단위 split
                     False         — query 단위 random split

    Returns:
        dict[str, Set[str]] — {"train": {...qids}, "valid": {...}, "test": {...}}
    """
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    split_path = SPLIT_DIR / _split_filename(group_aware)

    # 이미 만들어진 split 파일이 있으면 그대로 로드 (재현성)
    if split_path.exists() and not force:
        with split_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        return {k: set(v) for k, v in raw.items()}

    # JSONL 전체 순회로 query_id 수집
    query_ids = _collect_query_ids(data_path)
    rng = random.Random(SPLIT_SEED)   # 재현성 위해 seed 고정

    if group_aware:
        # ─── Group-aware split (권장) ───
        # 1) source paper 단위로 query 묶기
        paper_to_queries: Dict[str, List[str]] = defaultdict(list)
        for qid in query_ids:
            paper_to_queries[_source_paper_id(qid)].append(qid)

        # 2) paper 리스트 만든 후 셔플 (query 가 아니라 paper 를 셔플!)
        source_papers = list(paper_to_queries.keys())
        rng.shuffle(source_papers)

        # 3) paper 단위로 slice
        n_papers = len(source_papers)
        n_train = int(n_papers * TRAIN_RATIO)
        n_valid = int(n_papers * VALID_RATIO)
        train_papers = source_papers[:n_train]
        valid_papers = source_papers[n_train : n_train + n_valid]
        test_papers  = source_papers[n_train + n_valid :]

        # 4) 각 paper 의 query 들을 같은 split 으로 몰아넣음
        # 같은 paper 의 query 는 무조건 같은 split → leakage 0
        splits = {
            "train": {q for p in train_papers for q in paper_to_queries[p]},
            "valid": {q for p in valid_papers for q in paper_to_queries[p]},
            "test":  {q for p in test_papers  for q in paper_to_queries[p]},
        }

        # 로그
        print(
            f"[group_aware split] {n_papers} source papers -> "
            f"train={len(train_papers)}, valid={len(valid_papers)}, test={len(test_papers)}"
        )
        print(
            f"  queries -> train={len(splits['train'])}, "
            f"valid={len(splits['valid'])}, test={len(splits['test'])}"
        )
    else:
        # ─── Random query-level split (안전성 떨어짐) ───
        rng.shuffle(query_ids)
        n = len(query_ids)
        n_train = int(n * TRAIN_RATIO)
        n_valid = int(n * VALID_RATIO)
        splits = {
            "train": set(query_ids[:n_train]),
            "valid": set(query_ids[n_train : n_train + n_valid]),
            "test":  set(query_ids[n_train + n_valid :]),
        }

    # JSON 으로 저장 (set 은 직렬화 안 되므로 sorted list 로)
    with split_path.open("w", encoding="utf-8") as f:
        json.dump({k: sorted(v) for k, v in splits.items()}, f)

    return splits


def load_splits(group_aware: bool = True) -> Dict[str, Set[str]]:
    """저장된 split 파일 로드. 없으면 build_splits() 호출.

    Stage 5 (pair_builder, evaluate_cascade) 도 이 함수 호출 →
    Stage 4 가 만든 split 을 그대로 재사용 (정합성).
    """
    split_path = SPLIT_DIR / _split_filename(group_aware)
    if not split_path.exists():
        # 처음 호출이면 새로 만들기
        return build_splits(group_aware=group_aware)
    with split_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return {k: set(v) for k, v in raw.items()}


def verify_no_leakage(splits: Dict[str, Set[str]]) -> Tuple[bool, dict]:
    """모든 paper 가 단 하나의 split 에만 속하는지 검증.

    [수동 안전장치]
    - group_aware=True 로 build 했어도 혹시 모를 버그 검출
    - train.py 가 학습 시작 시 자동 호출하여 로그에 출력

    Returns:
        (is_ok: bool, leaked: dict)
            is_ok=True 면 leakage 없음 (정상)
            leaked  = {paper_id: {splits...}} — 여러 split 에 등장한 paper
    """
    paper_to_splits: Dict[str, Set[str]] = defaultdict(set)
    for split_name, qids in splits.items():
        for qid in qids:
            paper_to_splits[_source_paper_id(qid)].add(split_name)

    # 2개 이상의 split 에 등장하는 paper 추출
    leaked = {p: s for p, s in paper_to_splits.items() if len(s) > 1}
    return (len(leaked) == 0, leaked)
