"""
infer.py — PersonalizedCrossEncoder 추론

주어진 (query, author_id, indoc_paper_ids) + 후보 논문 풀에서
상위 K개 논문을 반환한다.

실행:
  python infer.py \
      --checkpoint 7.Scorer/checkpoints/best.pt \
      --candidates-jsonl archive3/candidates.jsonl \
      --profile-jsonl 6.AuthorProfile/author_profiles.jsonl \
      --query "We propose a new method for citation recommendation" \
      --author-id 12345678 \
      --indoc-paper-ids "s2_abc123,arxiv_2301.00001" \
      --top-k 10 \
      --device cuda

또는 Python API로 직접 사용:
  from infer import PersonalizedCEInfer
  scorer = PersonalizedCEInfer(checkpoint, candidates_jsonl, profile_jsonl)
  results = scorer.score(query, author_id, indoc_ids, top_k=10)
"""

import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from model   import PersonalizedCrossEncoder
from dataset import (
    SPECTER2Encoder,
    load_author_profiles,
    load_candidates,
    MAX_PROFILE,
    MAX_INDOC,
    TYPE_PROFILE,
    TYPE_INDOC,
)


class PersonalizedCEInfer:
    """
    추론 인터페이스.

    Parameters
    ----------
    checkpoint       : 학습된 모델 가중치 경로 (best.pt)
    candidates_jsonl : archive3/candidates.jsonl
    profile_jsonl    : 6.AuthorProfile/author_profiles.jsonl
    device           : "cuda" or "cpu"
    batch_size       : 후보 배치 크기 (메모리에 따라 조절)
    specter_cache    : 사전 계산된 {paper_id: np.ndarray} dict 또는 pkl 경로
    """

    def __init__(
        self,
        checkpoint: str,
        candidates_jsonl: str,
        profile_jsonl: str,
        device: str = "cpu",
        batch_size: int = 64,
        specter_cache=None,
    ):
        self.device     = torch.device(device)
        self.batch_size = batch_size

        # 모델 로드
        print("[Infer] 모델 로드 중 …")
        self.model = PersonalizedCrossEncoder().to(self.device)
        state = torch.load(checkpoint, map_location=self.device, weights_only=False)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        self.model.load_state_dict(state)
        self.model.eval()

        # 데이터 로드
        print("[Infer] 후보 / 저자 프로필 로드 중 …")
        self.candidates = load_candidates(candidates_jsonl)
        self.candidate_ids = list(self.candidates.keys())
        self.profiles   = load_author_profiles(profile_jsonl)

        # SPECTER2 인코더
        self.specter = SPECTER2Encoder(device=device)

        # 임베딩 캐시 (paper_id → np.ndarray)
        self._emb_cache: Dict[str, np.ndarray] = {}
        if specter_cache is not None:
            if isinstance(specter_cache, str):
                import pickle
                print(f"[Infer] SPECTER2 캐시 로드: {specter_cache}")
                with open(specter_cache, "rb") as f:
                    self._emb_cache = pickle.load(f)
                print(f"[Infer] 캐시 {len(self._emb_cache):,}개 로드 완료")
            elif isinstance(specter_cache, dict):
                self._emb_cache = specter_cache

    # ── 논문 임베딩 (캐시 우선) ───────────────────────────────────────────────

    def _encode_paper(self, paper: Dict) -> np.ndarray:
        pid = paper.get("paper_id") or paper.get("paperId") or ""
        if pid and pid in self._emb_cache:
            return self._emb_cache[pid]
        vec = self.specter.encode_paper(paper)
        if pid:
            self._emb_cache[pid] = vec
        return vec

    # ── 상태 벡터 구성 ────────────────────────────────────────────────────────

    def _build_state(
        self,
        author_id: Optional[str],
        indoc_ids: List[str],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            state_embeds : (1, N, 768)
            state_types  : (1, N)
            state_mask   : (1, N)
        """
        embeds, types = [], []

        # P_u
        if author_id and author_id in self.profiles:
            for paper in self.profiles[author_id][:MAX_PROFILE]:
                vec = self._encode_paper(paper)
                embeds.append(vec)
                types.append(TYPE_PROFILE)

        # Ĉ<t
        for pid in indoc_ids[:MAX_INDOC]:
            if pid in self.candidates:
                vec = self._encode_paper(self.candidates[pid])
            else:
                continue
            embeds.append(vec)
            types.append(TYPE_INDOC)

        if not embeds:
            embeds = [np.zeros(768, dtype=np.float32)]
            types  = [TYPE_PROFILE]
            mask   = np.array([[True]])
        else:
            mask = np.ones((1, len(embeds)), dtype=bool)

        se = torch.tensor(np.stack(embeds)[None].astype(np.float32))  # (1, N, 768)
        st = torch.tensor(np.array(types, dtype=np.int64)[None])      # (1, N)
        sm = torch.tensor(mask)                                        # (1, N)
        return se.to(self.device), st.to(self.device), sm.to(self.device)

    # ── 후보 텍스트 준비 ──────────────────────────────────────────────────────

    def _cand_text(self, paper: Dict) -> str:
        return ((paper.get("title") or "") + " " + (paper.get("abstract") or "")).strip()[:512]

    # ── 스코어링 ──────────────────────────────────────────────────────────────

    @torch.no_grad()
    def score(
        self,
        query: str,
        author_id: Optional[str],
        indoc_ids: Optional[List[str]] = None,
        candidate_ids: Optional[List[str]] = None,
        top_k: int = 10,
    ) -> List[Dict]:
        """
        Parameters
        ----------
        query         : 현재 문맥 텍스트 (c_t)
        author_id     : 저자 ID (P_u 구성용)
        indoc_ids     : 이미 인용된 논문 ID 목록 (Ĉ<t)
        candidate_ids : 스코어링할 후보 ID 목록 (None이면 전체)
        top_k         : 반환할 상위 논문 수

        Returns
        -------
        list of {paper_id, title, score}
        """
        if indoc_ids is None:
            indoc_ids = []
        if candidate_ids is None:
            candidate_ids = self.candidate_ids

        se, st, sm = self._build_state(author_id, indoc_ids)

        all_ids:    List[str]   = []
        all_scores: List[float] = []

        for i in range(0, len(candidate_ids), self.batch_size):
            chunk = [pid for pid in candidate_ids[i : i + self.batch_size]
                     if pid in self.candidates]
            if not chunk:
                continue
            B = len(chunk)   # 필터 후 실제 배치 크기

            queries    = [query] * B
            cand_texts = [self._cand_text(self.candidates[pid]) for pid in chunk]

            enc = self.model.tokenize(queries, cand_texts).to(self.device)

            # 상태를 배치 크기만큼 복사
            se_b = se.expand(B, -1, -1)
            st_b = st.expand(B, -1)
            sm_b = sm.expand(B, -1)

            scores = self.model(
                enc["input_ids"], enc["attention_mask"],
                se_b, st_b, sm_b,
            )
            all_ids.extend(chunk)
            all_scores.extend(scores.cpu().tolist())

        # 상위 K 선택
        ranked = sorted(
            zip(all_ids, all_scores),
            key=lambda x: x[1],
            reverse=True,
        )[:top_k]

        return [
            {
                "paper_id": pid,
                "title": self.candidates[pid].get("title", ""),
                "score": sc,
            }
            for pid, sc in ranked
        ]


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",       required=True)
    parser.add_argument("--candidates-jsonl", required=True)
    parser.add_argument("--profile-jsonl",    required=True)
    parser.add_argument("--query",            required=True, help="현재 인용 문맥")
    parser.add_argument("--author-id",        default=None)
    parser.add_argument("--indoc-paper-ids",  default="",   help="쉼표 구분 paper_id")
    parser.add_argument("--top-k",   type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device",  default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    indoc_ids = [x.strip() for x in args.indoc_paper_ids.split(",") if x.strip()]

    scorer = PersonalizedCEInfer(
        checkpoint       = args.checkpoint,
        candidates_jsonl = args.candidates_jsonl,
        profile_jsonl    = args.profile_jsonl,
        device           = args.device,
        batch_size       = args.batch_size,
    )

    results = scorer.score(
        query      = args.query,
        author_id  = args.author_id,
        indoc_ids  = indoc_ids,
        top_k      = args.top_k,
    )

    print(f"\n=== Top-{args.top_k} 추천 결과 ===")
    for rank, r in enumerate(results, 1):
        print(f"{rank:2d}. [{r['score']:+.3f}] {r['paper_id']}  {r['title'][:60]}")


if __name__ == "__main__":
    main()
