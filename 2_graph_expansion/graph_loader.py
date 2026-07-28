from __future__ import annotations
import pickle, zipfile
from typing import List


class CitationGraphPKL:
    """citation_graph.zip 로드 wrapper."""

    def __init__(self, zip_path: str) -> None:
        with zipfile.ZipFile(zip_path, "r") as zf:
            with zf.open("citation_graph.pkl") as f:
                data = pickle.load(f)
        self._forward = data["forward"]
        self._backward = data["backward"]

    def references(self, paper_id: str) -> List[str]:
        return self._forward.get(paper_id, [])

    def cited_by(self, paper_id: str) -> List[str]:
        return self._backward.get(paper_id, [])
