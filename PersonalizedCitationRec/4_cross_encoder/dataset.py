"""
dataset.py — PersonalizedCEDataset

citation_context_dataset.jsonl + author_profiles.jsonl +
candidates.jsonl (SPECTER2 임베딩 미리 계산) 를 읽어
학습 배치를 구성한다.

배치 구조 (한 샘플 = 1 positive + K-1 negatives):
  input_ids      (K, seq_len)  — [CLS] c_t [SEP] paper_title+abs [SEP]
  attention_mask (K, seq_len)
  state_embeds   (K, N, 768)   — P_u + Ĉ<t SPECTER2 embeddings
  state_types    (K, N)        — 0=profile 1=in-doc
  state_mask     (K, N)        — True=유효
  labels         (K,)          — 0 번이 positive (positive-first 방식)

scheduled_sampling:
  p_use_pred ∈ [0,1] 로 Ĉ<t를 ground-truth에서
  모델 예측으로 교체하는 비율 조절

[수정] P_u 시간순 필터링:
  source paper 출판연도보다 이전 논문만 저자 프로필에 포함
  (미래 정보 누수 방지)
"""

import json
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

MAX_PROFILE = 16   # P_u에서 사용할 최대 논문 수
MAX_INDOC   = 20   # Ĉ<t에서 사용할 최대 논문 수 (목표: 20)
MAX_STATE   = MAX_PROFILE + MAX_INDOC   # N = 36
TYPE_PROFILE = 0
TYPE_INDOC   = 1


# ── 파일 로더 ─────────────────────────────────────────────────────────────────

def load_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_author_profiles(path: str) -> Dict[str, List[Dict]]:
    """
    author_id → list of {paper_id, title, abstract, year, fields}
    """
    profiles: Dict[str, List[Dict]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            aid = obj.get("author_id")
            if aid:
                profiles[aid] = obj.get("papers", [])
    return profiles


def load_candidates(path: str) -> Dict[str, Dict]:
    """
    paper_id → {title, abstract, ...}
    """
    cands: Dict[str, Dict] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            pid = obj.get("paper_id")
            if pid:
                cands[pid] = obj
    return cands


# ── SPECTER2 인코더 ───────────────────────────────────────────────────────────

class SPECTER2Encoder:
    """
    논문 title+abstract → 768-dim SPECTER2 임베딩.
    처음 호출 때 모델 로드, 이후 캐시 활용.
    """

    def __init__(self, model_name: str = "allenai/specter2_base", device: str = "cpu"):
        from transformers import AutoTokenizer, AutoModel
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()
        self.device = device
        self._cache: Dict[str, np.ndarray] = {}

    @torch.no_grad()
    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        all_vecs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)
            out = self.model(**enc)
            vecs = out.last_hidden_state[:, 0, :].cpu().numpy()
            all_vecs.append(vecs)
        return np.concatenate(all_vecs, axis=0)

    def encode_paper(self, paper: Dict) -> np.ndarray:
        """단일 논문 → 임베딩 (캐시 활용)."""
        pid = paper.get("paper_id") or paper.get("paperId") or ""
        if pid and pid in self._cache:
            return self._cache[pid]
        text = (paper.get("title") or "") + " " + (paper.get("abstract") or "")
        text = text.strip()[:1024]
        vec = self.encode([text])[0]
        if pid:
            self._cache[pid] = vec
        return vec


# ── Dataset ───────────────────────────────────────────────────────────────────

class PersonalizedCEDataset(Dataset):
    """
    Parameters
    ----------
    context_jsonl   : 5.CitationContext/citation_context_dataset.jsonl
    profile_jsonl   : 6.AuthorProfile/author_profiles.jsonl
    candidates_jsonl: archive3/candidates.jsonl
    author_map      : source_paper_id → author_id  (없으면 None → P_u 비어있음)
    neg_per_pos     : 1 샘플당 negative 수 (default 15 → 배치 크기 16)
    max_text_len    : CE 입력 최대 토큰 수
    p_use_pred      : scheduled sampling 비율 (0=GT, 1=예측만 사용)
    pred_embeds     : {paper_id → np.ndarray} 모델이 예측한 Ĉ<t 임베딩 (scheduled sampling)
    """

    def __init__(
        self,
        context_jsonl: str,
        profile_jsonl: str,
        candidates_jsonl: str,
        author_map: Optional[Dict[str, str]] = None,
        neg_per_pos: int = 15,
        max_text_len: int = 512,
        p_use_pred: float = 0.0,
        pred_embeds: Optional[Dict[str, np.ndarray]] = None,
        specter_device: str = "cpu",
        specter_cache: Optional[Dict[str, np.ndarray]] = None,
    ):
        self.neg_per_pos = neg_per_pos
        self.max_text_len = max_text_len
        self.p_use_pred = p_use_pred
        self.pred_embeds = pred_embeds or {}

        print("데이터 로딩 중 …")
        all_contexts = load_jsonl(context_jsonl)
        self.profiles = load_author_profiles(profile_jsonl)
        self.candidates = load_candidates(candidates_jsonl)
        self.candidate_ids = list(self.candidates.keys())
        self.author_map = author_map or {}

        # usable_for_training=True인 샘플만 학습에 사용
        self.contexts = [
            ctx for ctx in all_contexts
            if ctx.get("usable_for_training", ctx.get("cited_paper_id") is not None)
        ]

        # ── [수정] paper_year_map 구성: paper_id → year (프로필에서 추출) ──
        # P_u 시간순 필터링에 사용
        self.paper_year_map: Dict[str, int] = {}
        for papers in self.profiles.values():
            for p in papers:
                pid = p.get("paper_id")
                yr  = p.get("year")
                if pid and yr:
                    self.paper_year_map[pid] = int(yr)
        print(f"paper_year_map: {len(self.paper_year_map):,}개 논문 연도 정보 로드")

        # Ĉ<t: source_paper_id별 누적 인용 목록 (문서 내 순서 기반)
        self._indoc_prefix: List[List[str]] = []
        seen: Dict[str, List[str]] = {}
        last_index: Dict[str, int] = {}

        for ctx in self.contexts:
            src   = ctx["source_paper_id"]
            c_idx = ctx.get("citation_part_index")

            if c_idx is not None:
                if src in last_index and c_idx < last_index[src]:
                    raise ValueError(
                        f"citation_part_index 감소 감지: "
                        f"source={src}, prev={last_index[src]}, cur={c_idx}"
                    )
                last_index[src] = c_idx

            prev = list(seen.get(src, []))
            self._indoc_prefix.append(prev)

            rep_pid = ctx.get("representative_cited_paper_id") or ctx.get("cited_paper_id")
            if rep_pid and rep_pid in self.candidates:
                if src not in seen:
                    seen[src] = []
                seen[src].append(rep_pid)

        # SPECTER2 캐시
        self._specter_cache: Dict[str, np.ndarray] = specter_cache or {}
        if self._specter_cache:
            print(f"[SPECTER2 캐시] {len(self._specter_cache):,}개 임베딩 로드됨")

        self._specter: Optional[SPECTER2Encoder] = None
        self._specter_device = specter_device

        n_all = len(all_contexts)
        print(f"contexts: {len(self.contexts):,} (usable) / {n_all:,} (total)  "
              f"authors: {len(self.profiles):,}  candidates: {len(self.candidates):,}")
        avg_indoc = sum(len(v) for v in self._indoc_prefix) / max(len(self._indoc_prefix), 1)
        print(f"평균 Ĉ<t 길이: {avg_indoc:.2f}")

    def _encode_paper(self, paper: Dict) -> Optional[np.ndarray]:
        pid = paper.get("paper_id") or paper.get("paperId") or ""
        if pid and pid in self._specter_cache:
            return self._specter_cache[pid]
        return self.specter.encode_paper(paper)

    @property
    def specter(self) -> SPECTER2Encoder:
        if self._specter is None:
            print("[SPECTER2] 모델 로드 중 …")
            self._specter = SPECTER2Encoder(device=self._specter_device)
        return self._specter

    def __len__(self) -> int:
        return len(self.contexts)

    def _get_state(
        self,
        source_paper_id: str,
        gt_indoc: List[str],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        P_u + Ĉ<t 상태 임베딩을 구성한다.

        [수정] P_u: source paper 출판연도보다 이전 논문만 포함 (시간순 필터링)
               최신 순으로 정렬 후 MAX_PROFILE개 선택

        Returns:
            embeds     (N, 768)
            types      (N,)
            mask       (N,)  True=유효
        """
        # ── [수정] P_u: 시간순 필터링 적용 ──
        author_id = self.author_map.get(source_paper_id)
        profile_papers = []
        if author_id and author_id in self.profiles:
            src_year = self.paper_year_map.get(source_paper_id)
            all_profile = self.profiles[author_id]
            if src_year is not None:
                # source paper 출판연도보다 이전 논문만 포함
                filtered = [
                    p for p in all_profile
                    if p.get("year") and int(p["year"]) < src_year
                ]
            else:
                # src_year 없으면 year 정보 있는 논문만 포함
                filtered = [p for p in all_profile if p.get("year")]
            # 최신 순 정렬 → 최근 MAX_PROFILE개
            filtered.sort(key=lambda p: int(p["year"]), reverse=True)
            profile_papers = filtered[:MAX_PROFILE]

        # Ĉ<t
        indoc_ids = gt_indoc[:MAX_INDOC]

        embeds = []
        types  = []

        for paper in profile_papers:
            vec = self._encode_paper(paper)
            if vec is not None:
                embeds.append(vec)
                types.append(TYPE_PROFILE)

        for pid in indoc_ids:
            if pid in self.pred_embeds and random.random() < self.p_use_pred:
                vec = self.pred_embeds[pid]
            else:
                cand = self.candidates.get(pid)
                if cand is None:
                    continue
                vec = self._encode_paper(cand)
                if vec is None:
                    continue
            embeds.append(vec)
            types.append(TYPE_INDOC)

        n = len(embeds)
        if n == 0:
            embeds = [np.zeros(768, dtype=np.float32)]
            types  = [TYPE_PROFILE]
            mask   = np.array([False])
        else:
            mask = np.ones(n, dtype=bool)

        return (
            np.stack(embeds).astype(np.float32),
            np.array(types, dtype=np.int64),
            mask,
        )

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ctx = self.contexts[idx]
        source_pid   = ctx["source_paper_id"]
        context_text = ctx["context_text"]
        cited_pid    = ctx["cited_paper_id"]
        cited_title  = ctx.get("cited_title", "")
        cited_abs    = ctx.get("cited_abstract", "")

        pos_text = (cited_title + " " + cited_abs).strip()[:512]

        neg_ids = []
        seen_neg = {cited_pid}
        while len(neg_ids) < self.neg_per_pos:
            pid = random.choice(self.candidate_ids)
            if pid not in seen_neg:
                neg_ids.append(pid)
                seen_neg.add(pid)
        neg_texts = [
            (
                (self.candidates[pid].get("title") or "") + " " +
                (self.candidates[pid].get("abstract") or "")
            ).strip()[:512]
            for pid in neg_ids
        ]

        gt_indoc: List[str] = self._indoc_prefix[idx]

        state_embeds, state_types, state_mask = self._get_state(source_pid, gt_indoc)

        return {
            "query": context_text,
            "pos_text": pos_text,
            "neg_texts": neg_texts,
            "state_embeds": state_embeds,
            "state_types":  state_types,
            "state_mask":   state_mask,
        }


# ── Collate ───────────────────────────────────────────────────────────────────

def collate_fn(batch: List[Dict], model) -> Dict[str, torch.Tensor]:
    K = 1 + len(batch[0]["neg_texts"])
    B = len(batch)

    queries    = []
    candidates = []
    for item in batch:
        q = item["query"]
        for text in [item["pos_text"]] + item["neg_texts"]:
            queries.append(q)
            candidates.append(text)

    enc = model.tokenize(queries, candidates, max_length=512)

    max_n = max(item["state_embeds"].shape[0] for item in batch)
    s_dim = 768

    state_embeds_list = []
    state_types_list  = []
    state_mask_list   = []

    for item in batch:
        se = item["state_embeds"]
        st = item["state_types"]
        sm = item["state_mask"]
        ni = se.shape[0]
        pad = max_n - ni
        if pad > 0:
            se = np.concatenate([se, np.zeros((pad, s_dim), dtype=np.float32)], axis=0)
            st = np.concatenate([st, np.zeros(pad, dtype=np.int64)],            axis=0)
            sm = np.concatenate([sm, np.zeros(pad, dtype=bool)],                axis=0)
        state_embeds_list.append(np.tile(se[None], (K, 1, 1)))
        state_types_list .append(np.tile(st[None], (K, 1)))
        state_mask_list  .append(np.tile(sm[None], (K, 1)))

    state_embeds = torch.tensor(np.concatenate(state_embeds_list, axis=0))
    state_types  = torch.tensor(np.concatenate(state_types_list,  axis=0))
    state_mask   = torch.tensor(np.concatenate(state_mask_list,   axis=0))

    labels = torch.zeros(B, dtype=torch.long)

    return {
        "input_ids":      enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "state_embeds":   state_embeds,
        "state_types":    state_types,
        "state_mask":     state_mask,
        "labels":         labels,
        "K":              K,
        "B":              B,
    }
