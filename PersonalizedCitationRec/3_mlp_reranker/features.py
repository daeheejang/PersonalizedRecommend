"""Stage 4 입력 변환 모듈.

candidate dict (JSONL 의 한 줄에서 추출) → numpy / torch 텐서 변환.

[데이터 흐름]
  graph/output_graph_stage3.jsonl 의 한 줄 (한 query):
    {
      "query_id": "...",
      "target_ids": [...],
      "candidates": [
        {                                    # ← 한 candidate dict
          "paper_id": "s2_xxx",
          "is_target": true/false,           # label (정답 여부)
          "semantic_score": 0.84,
          "bib_score": 0.01,
          "graph_score": 0.32,
          "log_citation_count": 4.7,
          "recency_score": 0.5,
          "is_reference": false,
          "is_cited_by": true,
          "log_reference_count": 3.2,
          ...
        },
        ...  # 225개
      ]
    }

  ↓ candidate_to_vector
   각 candidate dict → np.ndarray(13,)  (FEATURE_NAMES 순서대로)

  ↓ batch_candidates_to_tensor
   225개 candidate dict 리스트 → (torch.Tensor(225, 13), torch.Tensor(225,) labels, paper_ids)

  ↓ MLP forward
   (225, 13) → (225,) scores
"""
from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np

from .config import FEATURE_NAMES


def _log1p(value: Any) -> float:
    """안전한 log1p — None / NaN / 음수 모두 0.0 처리.

    log_reference_count 같은 feature 의 raw 입력이 누락된 경우 대비.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        # value 가 None 이거나 문자열 등 변환 불가능
        return 0.0
    if math.isnan(v) or v < 0:
        # NaN 또는 음수는 의미 없음 → 0 으로
        return 0.0
    return float(np.log1p(v))   # log(1+v), v=0 이면 0


def candidate_to_vector(candidate: Dict[str, Any]) -> np.ndarray:
    """candidate dict 1개 → numpy float32 벡터 (길이 13).

    FEATURE_NAMES 순서대로 값을 뽑아내며, 누락된 값은 0 또는 기본값으로 대체.
    이 dict 는 JSONL 의 candidates 리스트에서 꺼낸 것.
    """
    # ─── inv_graph_distance 특수 처리 ───
    # graph_distance 가 직접 있으면 거기서 계산, 없으면 0.0
    # (graph 모듈이 이미 inv_graph_distance 로 저장하면 이 분기 안 탐)
    graph_distance = candidate.get("graph_distance")
    if graph_distance is None:
        inv_graph_distance = 0.0
    else:
        # 거리 d → 1/(1+d). d=0 이면 1.0, d=1 이면 0.5, d=2 이면 0.333...
        inv_graph_distance = 1.0 / (1.0 + float(graph_distance))

    # ─── 13 feature 값을 dict 로 모음 ───
    # 각 feature 마다 fallback 처리:
    #   - 키가 있으면 그 값을 float 변환
    #   - 키가 없으면 0 또는 안전한 기본값
    #   - bool 류 (is_reference, is_cited_by, source_*) 는 float 변환 후 0/1
    values = {
        # Semantic
        "semantic_score":      float(candidate.get("semantic_score", 0.0)),
        "bib_score":           float(candidate.get("bib_score", 0.0)),

        # Graph
        "graph_score":         float(candidate.get("graph_score", 0.0)),

        # log_citation_count — graph 출력에 직접 있으면 그대로, 없으면 citation_count 에서 계산
        "log_citation_count":  float(
            candidate.get("log_citation_count",
                          _log1p(candidate.get("citation_count", 0)))
        ),

        "recency_score":       float(candidate.get("recency_score", 0.0)),

        # bool flags → 0/1
        "is_reference":        float(bool(candidate.get("is_reference", False))),
        "is_cited_by":         float(bool(candidate.get("is_cited_by", False))),

        # log counts — 직접 키 없으면 raw count 에서 계산
        "log_reference_count": _log1p(candidate.get("reference_count", 0)),
        "log_cited_by_count":  _log1p(candidate.get("cited_by_count", 0)),
        "log_co_citation":     _log1p(candidate.get("co_citation", 0)),

        # graph distance proxy
        "inv_graph_distance":  inv_graph_distance,

        # Source flags
        "source_faiss":        float(bool(candidate.get("source_faiss", False))),
        "source_graph":        float(bool(candidate.get("source_graph", False))),
    }

    # FEATURE_NAMES 순서대로 값을 추출하여 numpy 배열로
    # (이 순서가 학습된 모델의 입력 순서와 일치해야 함!)
    return np.array([values[name] for name in FEATURE_NAMES], dtype=np.float32)


def batch_candidates_to_tensor(candidates: List[Dict[str, Any]]):
    """candidate dict 리스트 → (features, labels, paper_ids) 튜플.

    한 query 의 모든 candidates 를 한 번에 텐서화.

    Args:
        candidates: 한 query 의 candidates 리스트 (보통 225개).
                    각 dict 는 "paper_id", "is_target", 그리고 13 feature 키들을 가짐.

    Returns:
        features  : torch.Tensor (n_candidates, 13)  ← MLP 입력
        labels    : torch.Tensor (n_candidates,)     ← 정답 여부 (0 or 1)
        paper_ids : List[str]                        ← 평가/저장용 paper_id 리스트
    """
    import torch

    # ─── (1) 모든 candidate 를 13d 벡터로 → (n_candidates, 13) ───
    # np.stack 으로 한 번에 쌓음
    matrix = np.stack([candidate_to_vector(c) for c in candidates], axis=0)

    # ─── (2) is_target 을 binary label 로 추출 → (n_candidates,) ───
    # 핵심: is_target 은 FEATURE_NAMES 에 없으니 입력에 안 들어감 (label 로만 쓰임)
    # → 데이터 누수 없음!
    labels = np.array(
        [1.0 if c.get("is_target") else 0.0 for c in candidates],
        dtype=np.float32,
    )

    # ─── (3) paper_id 리스트 추출 (평가 / 저장 시 필요) ───
    paper_ids = [c["paper_id"] for c in candidates]

    # torch 텐서로 변환해서 반환
    return torch.from_numpy(matrix), torch.from_numpy(labels), paper_ids
