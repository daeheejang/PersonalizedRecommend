"""precompute_specter2.py — SPECTER2 임베딩 사전 계산.

author_profiles.jsonl + candidates.jsonl의 모든 논문을 GPU로 일괄 인코딩해
specter2_embeddings.pkl 에 저장한다.

학습 시 이 파일을 --specter-cache 로 넘기면 on-the-fly 인코딩 없이
dict lookup만으로 임베딩을 가져와 학습 속도가 대폭 향상된다.

실행:
    python3 precompute_specter2.py \
        --profile-jsonl    user_profile/author_profiles.jsonl \
        --candidates-jsonl user_profile/candidates.jsonl \
        --output           user_profile/specter2_embeddings.pkl \
        --device cuda
"""

import argparse
import json
import os
import pickle
from typing import Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


def load_papers_from_profiles(path: str) -> Dict[str, Tuple[str, str]]:
    """author_profiles.jsonl → {paper_id: (title, abstract)}"""
    papers = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            for p in obj.get("papers", []):
                pid = p.get("paper_id") or p.get("paperId") or ""
                if pid and pid not in papers:
                    title = p.get("title") or ""
                    abstract = p.get("abstract") or ""
                    papers[pid] = (title, abstract)
    return papers


def load_papers_from_candidates(path: str) -> Dict[str, Tuple[str, str]]:
    """candidates.jsonl → {paper_id: (title, abstract)}"""
    papers = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            pid = obj.get("paper_id") or ""
            if pid and pid not in papers:
                title = obj.get("title") or ""
                abstract = obj.get("abstract") or ""
                papers[pid] = (title, abstract)
    return papers


def encode_all(
    papers: Dict[str, Tuple[str, str]],
    device: str = "cuda",
    batch_size: int = 64,
    model_name: str = "allenai/specter2_base",
) -> Dict[str, np.ndarray]:
    print(f"[SPECTER2] 모델 로드 중: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    pids = list(papers.keys())
    texts = [(papers[pid][0] + " " + papers[pid][1]).strip()[:1024] for pid in pids]

    embeddings: Dict[str, np.ndarray] = {}

    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="인코딩"):
            batch_pids  = pids[i : i + batch_size]
            batch_texts = texts[i : i + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(device)
            out  = model(**enc)
            vecs = out.last_hidden_state[:, 0, :].cpu().numpy()  # CLS
            for pid, vec in zip(batch_pids, vecs):
                embeddings[pid] = vec.astype(np.float32)

    return embeddings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-jsonl",    required=True)
    parser.add_argument("--candidates-jsonl", required=True)
    parser.add_argument("--output",           required=True)
    parser.add_argument("--device",           default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    print("프로필 논문 로드 중 …")
    profile_papers = load_papers_from_profiles(args.profile_jsonl)
    print(f"  프로필 논문: {len(profile_papers):,}")

    print("후보 논문 로드 중 …")
    candidate_papers = load_papers_from_candidates(args.candidates_jsonl)
    print(f"  후보 논문: {len(candidate_papers):,}")

    # 합치기 (중복 제거)
    all_papers = {**candidate_papers, **profile_papers}
    print(f"  총 유니크 논문: {len(all_papers):,}")

    embeddings = encode_all(all_papers, device=args.device, batch_size=args.batch_size)

    print(f"\n저장 중 → {args.output}")
    with open(args.output, "wb") as f:
        pickle.dump(embeddings, f, protocol=4)
    print(f"완료: {len(embeddings):,}개 임베딩 저장됨")


if __name__ == "__main__":
    main()
