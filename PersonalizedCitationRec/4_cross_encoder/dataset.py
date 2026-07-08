"""
dataset.py — PersonalizedCEDataset

citation_context_dataset.jsonl + author_profiles.jsonl +
candidates.jsonl (SPECTER2 임베딩 미리 계산) 를 읽어
학습 배치를 구성한다.

citation_context_dataset.jsonl 스키마 (build_context_from_eval.py 최신 출력):
  representative_cited_paper_id : candidates 풀 안에서 고정 선택된 대표 논문 (없으면 null)
  cited_paper_id                : representative_cited_paper_id 와 동일 (구형 호환용 미러 필드)
  usable_for_training            : false 면 학습 정답을 만들 수 없는 citation part
  citation_part_index            : source_paper_id 내 등장 순서 (0-based)
구형 JSONL(위 필드가 없는 경우)은 cited_paper_id 단일 필드만으로 fallback 동작한다.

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
  (이번 변경에서는 활성화하지 않음 — 기본값 0/None 유지)
"""

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

MAX_PROFILE = 16   # P_u에서 사용할 최대 논문 수
MAX_INDOC   = 8    # Ĉ<t에서 사용할 최대 논문 수
MAX_STATE   = MAX_PROFILE + MAX_INDOC   # N = 24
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


# ── citation context row 해석 (신형/구형 스키마 공통) ──────────────────────────

def _resolve_representative(ctx: Dict) -> Optional[str]:
    """
    이 citation part의 대표 논문 id를 반환한다.

    신형 스키마(representative_cited_paper_id 필드 존재)를 우선 사용하고,
    없으면 구형 스키마의 cited_paper_id로 fallback한다. 두 경우 모두 값이
    None일 수 있다(신형 스키마에서 후보가 하나도 없는 citation part).
    """
    if "representative_cited_paper_id" in ctx:
        return ctx["representative_cited_paper_id"]
    return ctx.get("cited_paper_id")


def _is_usable(ctx: Dict, representative: Optional[str], candidates: Dict[str, Dict]) -> bool:
    """
    이 citation part를 학습 샘플로 쓸 수 있는지 판정한다.

    대표 논문이 없거나(None) candidates 풀에 실제로 존재하지 않으면 사용할 수
    없다. usable_for_training 필드가 있으면 추가로 존중하되, candidates 존재
    여부는 항상 직접 재확인한다(업스트림 플래그를 맹신하지 않음). 구형
    스키마(usable_for_training 필드 없음)는 candidates 존재 여부만으로 판정한다
    (기존 build_context.py가 항상 candidates에 있는 것만 cited_paper_id로
    남겼으므로 이 조건만으로 기존 동작과 동일).
    """
    if representative is None:
        return False
    if representative not in candidates:
        return False
    if "usable_for_training" in ctx and not ctx["usable_for_training"]:
        return False
    return True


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
    ):
        self.neg_per_pos = neg_per_pos
        self.max_text_len = max_text_len
        self.p_use_pred = p_use_pred
        self.pred_embeds = pred_embeds or {}

        print("데이터 로딩 중 …")
        raw_contexts = load_jsonl(context_jsonl)
        self.profiles = load_author_profiles(profile_jsonl)
        self.candidates = load_candidates(candidates_jsonl)
        self.candidate_ids = list(self.candidates.keys())
        self.author_map = author_map or {}

        # Ĉ<t: source_paper_id별 누적 인용 목록 (문서 내 순서 기반, oracle).
        # raw_contexts 순서 = 문서 내 인용 등장 순서라고 가정한다(citation_part_index가
        # 있으면 그 값으로 순서 무결성을 검증하고, 없으면 파일 순서를 그대로 신뢰한다).
        #
        # usable_for_training=false(대표 논문을 candidates 풀에서 찾지 못한 citation
        # part)는 학습 샘플로 만들지 않고 history 누적에도 반영하지 않는다. 단, 이런
        # part가 있어도 그 이후 usable한 citation part의 순서 자체는 깨지지 않는다
        # (raw_contexts를 그대로 순회하며 건너뛸 뿐, 인덱스를 재계산하지 않음).
        self.contexts: List[Dict] = []          # 학습에 실제로 쓰이는 usable row만
        self._indoc_prefix: List[List[str]] = []  # self.contexts와 1:1 정렬

        seen: Dict[str, List[str]] = {}        # source_pid -> 누적된 대표 논문 목록(중복 제거 안 함)
        last_index: Dict[str, int] = {}        # source_pid -> 마지막으로 본 citation_part_index
        n_unusable = 0

        for ctx in raw_contexts:
            src = ctx["source_paper_id"]

            # citation_part_index 순서 무결성 검증 (신형 스키마에 있을 때만)
            if "citation_part_index" in ctx:
                idx_val = ctx["citation_part_index"]
                if src in last_index and idx_val < last_index[src]:
                    raise ValueError(
                        f"citation_part_index가 감소했습니다 (source_paper_id={src!r}, "
                        f"이전={last_index[src]}, 현재={idx_val}). "
                        f"{context_jsonl} 이 문서 내 citation 등장 순서대로 정렬되어 "
                        f"있는지 확인하세요 — 순서가 깨지면 Ĉ<t oracle history의 "
                        f"leakage 방지 보장이 무너집니다."
                    )
                last_index[src] = idx_val

            representative = _resolve_representative(ctx)
            usable = _is_usable(ctx, representative, self.candidates)

            # 현재 part를 history에 추가하기 "전"의 스냅샷 (self/future leakage 방지)
            prev = list(seen.get(src, []))

            if not usable:
                n_unusable += 1
                continue  # Dataset 샘플에서 제외, history에도 반영하지 않음

            self.contexts.append(ctx)
            self._indoc_prefix.append(prev)
            # 같은 논문이 여러 citation part의 대표로 반복돼도 중복 제거하지 않는다
            # (교수님 요구사항: citation part마다 대표 논문 1개씩 그대로 누적).
            seen[src] = seen.get(src, []) + [representative]

        # SPECTER2 인코더 (lazy init)
        self._specter: Optional[SPECTER2Encoder] = None
        self._specter_device = specter_device

        print(
            f"contexts: {len(raw_contexts):,} (usable: {len(self.contexts):,}, "
            f"unusable(제외): {n_unusable:,})  authors: {len(self.profiles):,}  "
            f"candidates: {len(self.candidates):,}"
        )
        avg_indoc = sum(len(v) for v in self._indoc_prefix) / max(len(self._indoc_prefix), 1)
        print(f"평균 Ĉ<t 길이: {avg_indoc:.2f}")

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
        Returns:
            embeds     (N, 768)
            types      (N,)
            mask       (N,)  True=유효
        """
        # P_u: 저자 과거 논문
        author_id = self.author_map.get(source_paper_id)
        profile_papers = []
        if author_id and author_id in self.profiles:
            profile_papers = self.profiles[author_id][:MAX_PROFILE]

        # Ĉ<t: scheduled sampling 적용
        indoc_ids = gt_indoc[:MAX_INDOC]
        if self.p_use_pred > 0 and self.pred_embeds:
            # p_use_pred 확률로 예측 임베딩 사용
            indoc_ids = [
                pid for pid in indoc_ids
                if random.random() > self.p_use_pred or pid in self.pred_embeds
            ]

        # 임베딩 계산
        embeds = []
        types  = []

        for paper in profile_papers:
            vec = self.specter.encode_paper(paper)
            embeds.append(vec)
            types.append(TYPE_PROFILE)

        for pid in indoc_ids:
            if pid in self.pred_embeds and random.random() < self.p_use_pred:
                vec = self.pred_embeds[pid]
            elif pid in self.candidates:
                vec = self.specter.encode_paper(self.candidates[pid])
            else:
                continue
            embeds.append(vec)
            types.append(TYPE_INDOC)

        n = len(embeds)
        if n == 0:
            # 상태 없음 → 0 벡터 1개, 마스크 True (attention NaN 방지)
            # gate=0 초기화라 tanh(0)=0 → 실제 영향 없음
            embeds = [np.zeros(768, dtype=np.float32)]
            types  = [TYPE_PROFILE]
            mask   = np.array([True])
        else:
            mask = np.ones(n, dtype=bool)

        return (
            np.stack(embeds).astype(np.float32),   # (N, 768)
            np.array(types, dtype=np.int64),        # (N,)
            mask,                                   # (N,)
        )

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ctx = self.contexts[idx]
        source_pid   = ctx["source_paper_id"]
        context_text = ctx["context_text"]
        # self.contexts는 __init__에서 이미 usable한 row만 필터링했으므로
        # cited_pid는 항상 None이 아니고 candidates에 존재함이 보장된다.
        cited_pid    = _resolve_representative(ctx)
        cited_title  = ctx.get("cited_title", "")
        cited_abs    = ctx.get("cited_abstract", "")

        # positive 텍스트
        pos_text = (cited_title + " " + cited_abs).strip()[:512]

        # negatives: candidates에서 랜덤 샘플 (매번 리스트 생성 방지)
        neg_ids = []
        while len(neg_ids) < self.neg_per_pos:
            pid = random.choice(self.candidate_ids)
            if pid != cited_pid:
                neg_ids.append(pid)
        neg_texts = [
            (
                (self.candidates[pid].get("title") or "") + " " +
                (self.candidates[pid].get("abstract") or "")
            ).strip()[:512]
            for pid in neg_ids
        ]

        # Ĉ<t: 이 인용 이전에 같은 논문에서 등장한 누적 인용 목록
        gt_indoc: List[str] = self._indoc_prefix[idx]

        state_embeds, state_types, state_mask = self._get_state(source_pid, gt_indoc)

        return {
            "query": context_text,
            "pos_text": pos_text,
            "neg_texts": neg_texts,
            "state_embeds": state_embeds,  # (N, 768)
            "state_types":  state_types,   # (N,)
            "state_mask":   state_mask,    # (N,)
        }


# ── Collate ───────────────────────────────────────────────────────────────────

def collate_fn(batch: List[Dict], model) -> Dict[str, torch.Tensor]:
    """
    배치 내 모든 (query, pos+neg) 쌍을 토크나이즈하고 상태를 패딩한다.

    출력 키:
        input_ids, attention_mask : (B*(K), seq_len)   K = 1+neg_per_pos
        state_embeds              : (B*(K), N, 768)
        state_types               : (B*(K), N)
        state_mask                : (B*(K), N)
        labels                    : (B,)  항상 0 (positive-first)
    """
    K = 1 + len(batch[0]["neg_texts"])
    B = len(batch)

    queries    = []
    candidates = []
    for item in batch:
        q = item["query"]
        # positive first, then negatives
        for text in [item["pos_text"]] + item["neg_texts"]:
            queries.append(q)
            candidates.append(text)

    # 토크나이즈
    enc = model.tokenize(queries, candidates, max_length=512)

    # 상태 패딩: 배치 내 최대 N 맞추기
    max_n = max(item["state_embeds"].shape[0] for item in batch)
    s_dim = 768

    state_embeds_list = []
    state_types_list  = []
    state_mask_list   = []

    for item in batch:
        se = item["state_embeds"]  # (ni, 768)
        st = item["state_types"]   # (ni,)
        sm = item["state_mask"]    # (ni,)
        ni = se.shape[0]
        pad = max_n - ni
        if pad > 0:
            se = np.concatenate([se, np.zeros((pad, s_dim), dtype=np.float32)], axis=0)
            st = np.concatenate([st, np.zeros(pad, dtype=np.int64)],            axis=0)
            sm = np.concatenate([sm, np.zeros(pad, dtype=bool)],                axis=0)
        # K 복사 (같은 저자 상태를 모든 후보에 공유)
        state_embeds_list.append(np.tile(se[None], (K, 1, 1)))   # (K, N, 768)
        state_types_list .append(np.tile(st[None], (K, 1)))       # (K, N)
        state_mask_list  .append(np.tile(sm[None], (K, 1)))       # (K, N)

    state_embeds = torch.tensor(np.concatenate(state_embeds_list, axis=0))  # (B*K, N, 768)
    state_types  = torch.tensor(np.concatenate(state_types_list,  axis=0))  # (B*K, N)
    state_mask   = torch.tensor(np.concatenate(state_mask_list,   axis=0))  # (B*K, N)

    labels = torch.zeros(B, dtype=torch.long)   # positive은 항상 index 0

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
