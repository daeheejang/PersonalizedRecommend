"""offline_adapter.py — Offline mode adapter for graph expansion.

Uses pre-computed JSONL (output_graph_stage3.jsonl) instead of live graph queries.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List


class OfflineGraphAdapter:
    """Wraps pre-computed graph expansion output for replay/evaluation."""

    def __init__(self, jsonl_path: str) -> None:
        self._data: Dict[str, dict] = {}
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    self._data[rec["query_id"]] = rec

    def get(self, query_id: str) -> dict:
        return self._data.get(query_id, {})

    def __len__(self) -> int:
        return len(self._data)
