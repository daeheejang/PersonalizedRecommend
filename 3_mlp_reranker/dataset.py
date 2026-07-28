"""Stage 4 데이터 로딩 — IterableDataset + ListDataset.

[두 가지 Dataset 의 역할]
    QueryRerankDataset       (IterableDataset) : train 용 — JSONL 스트리밍 (메모리 효율)
    QueryRerankListDataset   (Dataset)         : valid/test 용 — 메모리에 다 올림 (epoch 평가 빠름)

[데이터 흐름]
    JSONL 한 줄 = 한 query
       │
       ▼ _safe_load_line (JSON 파싱)
    rec = {"query_id": ..., "target_ids": [...], "candidates": [...225개...]}
       │
       ▼ batch_candidates_to_tensor (features.py)
    (features: torch.Tensor(225, 13), labels: torch.Tensor(225,), paper_ids: list)
       │
       ▼ collate_queries (한 batch 로 묶기)
    {"features": (B, 225, 13), "labels": (B, 225), "paper_ids": [B 개 리스트], ...}
       │
       ▼ MLP forward
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterator, List, Set

import torch
from torch.utils.data import Dataset, IterableDataset

from .features import batch_candidates_to_tensor
from .splits import _safe_load_line


class QueryRerankDataset(IterableDataset):
    """Train 용 — JSONL 을 한 줄씩 스트리밍.

    [왜 IterableDataset?]
    - 71k query × 225 candidates × 13 feature ≈ 200M floats = 800MB → 메모리 부담
    - IterableDataset 는 한 줄씩 yield → 메모리 일정

    [매 epoch 재시작]
    - PyTorch DataLoader 가 iter() 새로 호출하면 파일 처음부터 다시 읽음
    - 즉 shuffle 안 됨 (IterableDataset 의 한계)
    - train 시 shuffle 효과는 batch 안의 query 다양성으로 일부 보완

    [Split 필터링]
    - query_ids set 으로 train split 의 query 만 yield
    - test/valid split query 는 skip
    """

    def __init__(
        self,
        data_path: Path,
        query_ids: Set[str],
        max_queries: int | None = None,
    ):
        self.data_path = Path(data_path)
        self.query_ids = query_ids                # train split 의 query_id set
        self.max_queries = max_queries            # 디버그용 cap

    def __iter__(self) -> Iterator[dict]:
        """DataLoader 가 호출. JSONL 을 한 줄씩 yield.

        Yields:
            dict {
                "query_id"  : str,
                "target_ids": List[str],
                "features"  : torch.Tensor (225, 13),
                "labels"    : torch.Tensor (225,),
                "paper_ids" : List[str] (225개),
            }
        """
        seen = 0
        with self.data_path.open("r", encoding="utf-8") as f:
            for line in f:
                rec = _safe_load_line(line)
                if rec is None:
                    continue
                # split 필터링: train split 에 속하지 않으면 skip
                if rec["query_id"] not in self.query_ids:
                    continue
                # candidates → tensor 변환
                features, labels, paper_ids = batch_candidates_to_tensor(rec["candidates"])
                yield {
                    "query_id": rec["query_id"],
                    "target_ids": rec.get("target_ids", []),
                    "features": features,
                    "labels": labels,
                    "paper_ids": paper_ids,
                }
                seen += 1
                # max_queries 도달하면 중단 (디버그용)
                if self.max_queries is not None and seen >= self.max_queries:
                    break


class QueryRerankListDataset(Dataset):
    """Valid / Test 용 — 미리 메모리에 로드된 records.

    [왜 List 형태?]
    - valid/test 는 매 epoch 마다 같은 데이터 평가
    - 매번 JSONL 파싱하면 비효율 → 한 번 로드 후 메모리 유지
    - 일반 PyTorch Dataset (random access 가능)

    [메모리 부담]
    - valid+test 합쳐서 ~15k query × 225 cand × 13 = ~44M floats = 175MB
    - L4 GPU + 16GB RAM 환경에서 충분히 감당 가능
    """

    def __init__(self, records: List[dict]):
        self.records = records      # 이미 batch_candidates_to_tensor 거친 dict 리스트

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        return self.records[idx]


def load_split_records(
    data_path: Path,
    query_ids: Set[str],
    max_queries: int | None = None,
) -> List[dict]:
    """JSONL 전체 읽어서 특정 split 의 records 만 list 로.

    QueryRerankListDataset 의 생성자에 들어감.

    valid/test 만들 때 호출 — 한 번 호출로 메모리에 다 올림.
    """
    records: List[dict] = []
    with Path(data_path).open("r", encoding="utf-8") as f:
        for line in f:
            rec = _safe_load_line(line)
            if rec is None:
                continue
            if rec["query_id"] not in query_ids:
                continue
            features, labels, paper_ids = batch_candidates_to_tensor(rec["candidates"])
            records.append(
                {
                    "query_id": rec["query_id"],
                    "target_ids": rec.get("target_ids", []),
                    "features": features,
                    "labels": labels,
                    "paper_ids": paper_ids,
                }
            )
            if max_queries is not None and len(records) >= max_queries:
                break
    return records


def collate_queries(batch: List[dict]) -> dict:
    """DataLoader 가 호출 — 여러 query dict 를 한 batch dict 로 묶음.

    [입력]
        batch = [
            {"query_id": ..., "features": (225,13), "labels": (225,), ...},   ← query 1
            {"query_id": ..., "features": (225,13), "labels": (225,), ...},   ← query 2
            ...
            (총 batch_size 개)
        ]

    [출력]
        {
            "query_id":   List[str]                       (batch_size 개),
            "target_ids": List[List[str]]                 (각 query 의 정답 리스트),
            "features":   torch.Tensor (B, 225, 13)       ← stack
            "labels":     torch.Tensor (B, 225)           ← stack
            "paper_ids":  List[List[str]]                 (각 query 의 paper_ids),
        }

    [왜 features 만 stack?]
    - features / labels 는 모든 query 가 동일 shape → stack 가능
    - query_id, paper_ids 는 string list → list of list 로 유지
    """
    return {
        "query_id": [b["query_id"] for b in batch],
        "target_ids": [b["target_ids"] for b in batch],
        # (B, 225, 13)
        "features": torch.stack([b["features"] for b in batch], dim=0),
        # (B, 225)
        "labels": torch.stack([b["labels"] for b in batch], dim=0),
        "paper_ids": [b["paper_ids"] for b in batch],
    }
