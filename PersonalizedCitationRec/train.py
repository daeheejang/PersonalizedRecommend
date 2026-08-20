"""
train.py — PersonalizedCrossEncoder 학습

손실: ListwiseInfoNCE
  배치 내 각 query에 대해 [pos, neg1, neg2, ...] 점수를 softmax
  → cross-entropy (label=0)

Scheduled sampling:
  --ss-start  / --ss-end / --ss-epoch: p_use_pred를 선형 증가

실행:
  python train.py \
      --context-jsonl 5.CitationContext/citation_context_dataset.jsonl \
      --profile-jsonl 6.AuthorProfile/author_profiles.jsonl \
      --candidates-jsonl archive3/candidates.jsonl \
      --output-dir 7.Scorer/checkpoints \
      --epochs 10 \
      --batch-size 4 \
      --negs 15 \
      --lr 2e-5 \
      --device cuda
"""

import argparse
import json
import os
import random
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model   import PersonalizedCrossEncoder
from dataset import PersonalizedCEDataset, collate_fn


# ── 손실: ListwiseInfoNCE ──────────────────────────────────────────────────────

def listwise_infonce_loss(
    scores: torch.Tensor,   # (B*K,)  — flat
    B: int,
    K: int,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    scores를 (B, K) reshape 후
    softmax cross-entropy (label=0: positive first)
    """
    logits = scores.view(B, K) / temperature          # (B, K)
    labels = torch.zeros(B, dtype=torch.long, device=scores.device)
    return nn.functional.cross_entropy(logits, labels)


# ── 학습 루프 ─────────────────────────────────────────────────────────────────

def train_epoch(
    model: PersonalizedCrossEncoder,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    temperature: float = 1.0,
    grad_clip: float = 1.0,
) -> float:
    model.train()
    total_loss = 0.0

    for step, batch in enumerate(loader):
        query_input_ids      = batch["query_input_ids"]     .to(device)
        query_attention_mask = batch["query_attention_mask"].to(device)
        candidate_embeds     = batch["candidate_embeds"]    .to(device)
        state_embeds         = batch["state_embeds"]        .to(device)
        state_types          = batch["state_types"]         .to(device)
        state_mask           = batch["state_mask"]          .to(device)
        B = batch["B"]
        K = batch["K"]

        scores = model(
            query_input_ids, query_attention_mask,
            state_embeds, state_types, state_mask,
            candidate_embeds,
        )
        loss   = listwise_infonce_loss(scores, B, K, temperature)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item()
        if (step + 1) % 50 == 0:
            print(f"  step {step+1}/{len(loader)}  loss={loss.item():.4f}")

    return total_loss / len(loader)


@torch.no_grad()
def eval_epoch(
    model: PersonalizedCrossEncoder,
    loader: DataLoader,
    device: torch.device,
    temperature: float = 1.0,
) -> float:
    model.eval()
    total_loss = 0.0
    for batch in loader:
        query_input_ids      = batch["query_input_ids"]     .to(device)
        query_attention_mask = batch["query_attention_mask"].to(device)
        candidate_embeds     = batch["candidate_embeds"]    .to(device)
        state_embeds         = batch["state_embeds"]        .to(device)
        state_types          = batch["state_types"]         .to(device)
        state_mask           = batch["state_mask"]          .to(device)
        B = batch["B"]
        K = batch["K"]

        scores = model(
            query_input_ids, query_attention_mask,
            state_embeds, state_types, state_mask,
            candidate_embeds,
        )
        loss   = listwise_infonce_loss(scores, B, K, temperature)
        total_loss += loss.item()

    return total_loss / len(loader)


# ── Scheduled Sampling 비율 계산 ─────────────────────────────────────────────

def ss_ratio(epoch: int, ss_start: int, ss_end: int, ss_max_ratio: float) -> float:
    """에폭에 따라 p_use_pred를 선형 증가."""
    if epoch < ss_start:
        return 0.0
    if epoch >= ss_end:
        return ss_max_ratio
    return ss_max_ratio * (epoch - ss_start) / (ss_end - ss_start)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--context-jsonl",    required=True)
    parser.add_argument("--profile-jsonl",    required=True)
    parser.add_argument("--candidates-jsonl", required=True)
    parser.add_argument("--author-map",       default=None,
                        help="6.AuthorProfile/author_map.json (paper_id→author_id)")
    parser.add_argument("--output-dir",       default="7.Scorer/checkpoints")
    parser.add_argument("--epochs",       type=int,   default=10)
    parser.add_argument("--batch-size",   type=int,   default=4)
    parser.add_argument("--negs",         type=int,   default=15,   help="negative 수")
    parser.add_argument("--lr",           type=float, default=2e-5)
    parser.add_argument("--temperature",  type=float, default=1.0)
    parser.add_argument("--grad-clip",    type=float, default=1.0)
    parser.add_argument("--val-ratio",    type=float, default=0.05,  help="검증 분할 비율")
    parser.add_argument("--num-workers",  type=int,   default=0)
    parser.add_argument("--device",       default="cuda" if torch.cuda.is_available() else "cpu")
    # Scheduled sampling
    parser.add_argument("--ss-start",     type=int,   default=3,    help="scheduled sampling 시작 에폭")
    parser.add_argument("--ss-end",       type=int,   default=8,    help="최대 비율 도달 에폭")
    parser.add_argument("--ss-max-ratio", type=float, default=0.5,  help="최대 p_use_pred")
    # Resume
    parser.add_argument("--resume",       default=None,             help="체크포인트 경로")
    args = parser.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)

    # author_map 로드
    author_map = {}
    if args.author_map and os.path.exists(args.author_map):
        with open(args.author_map, encoding="utf-8") as f:
            author_map = json.load(f)
        print(f"author_map 로드: {len(author_map):,}개")

    # ── 데이터 로드 ──
    dataset = PersonalizedCEDataset(
        context_jsonl    = args.context_jsonl,
        profile_jsonl    = args.profile_jsonl,
        candidates_jsonl = args.candidates_jsonl,
        author_map       = author_map,
        neg_per_pos      = args.negs,
        specter_device   = args.device,
    )

    n_val   = max(1, int(len(dataset) * args.val_ratio))
    n_train = len(dataset) - n_val
    train_ds, val_ds = torch.utils.data.random_split(dataset, [n_train, n_val])
    print(f"train={n_train}  val={n_val}")

    # ── 모델 ──
    model = PersonalizedCrossEncoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        start_epoch = ck.get("epoch", 0) + 1
        print(f"[Resume] epoch {start_epoch}부터 재시작")

    best_val = float("inf")

    for epoch in range(start_epoch, args.epochs):
        # Scheduled sampling 비율 업데이트
        p_pred = ss_ratio(epoch, args.ss_start, args.ss_end, args.ss_max_ratio)
        dataset.p_use_pred = p_pred
        print(f"\n[Epoch {epoch+1}/{args.epochs}]  p_use_pred={p_pred:.3f}")

        # DataLoader (매 에폭 재생성해야 collate_fn이 최신 모델 참조)
        _collate = partial(collate_fn, model=model)
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, collate_fn=_collate,
        )
        val_loader = DataLoader(
            val_ds,   batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, collate_fn=_collate,
        )

        train_loss = train_epoch(model, train_loader, optimizer, device, args.temperature, args.grad_clip)
        val_loss   = eval_epoch (model, val_loader,              device, args.temperature)

        print(f"  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  gate={model.gate.item():.4f}")

        # 체크포인트 저장
        ck_path = os.path.join(args.output_dir, f"epoch_{epoch+1:02d}.pt")
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "val_loss": val_loss,
        }, ck_path)

        if val_loss < best_val:
            best_val = val_loss
            best_path = os.path.join(args.output_dir, "best.pt")
            torch.save(model.state_dict(), best_path)
            print(f"  → best 갱신 (val_loss={best_val:.4f})")

    print(f"\n[완료] best val_loss={best_val:.4f}  저장: {args.output_dir}/best.pt")


if __name__ == "__main__":
    main()
