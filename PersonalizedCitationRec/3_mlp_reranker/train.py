#!/usr/bin/env python3
"""Stage 4 학습 진입점 — Linear 또는 MLP reranker 학습.

[전체 흐름]
    1. argparse 로 CLI 인자 파싱 → TrainConfig 에 반영
    2. group-aware split 로드/생성 (data leakage 검증 자동)
    3. 모델 생성 (LinearReranker / MLPReranker)
    4. AdamW optimizer + DataLoader 셋업
    5. epoch 루프:
        - train_one_epoch  : 모든 batch 에 대해 forward → loss → backward → step
        - evaluate         : valid set 에서 Recall@K / MRR / NDCG 계산
        - best 갱신 시 best.pt 저장
    6. 최종 test set 평가 (best checkpoint 로드해서)
    7. history.json / test_metrics.json 저장

[사용 예시]
    # Linear baseline
    python -m stage4_reranking.train --model linear --epochs 10

    # MLP (skip + 2-hidden)
    python -m stage4_reranking.train --model mlp --hidden-dim 128 --epochs 20

    # 디버그 (200 query 만)
    python -m stage4_reranking.train --model mlp --max-queries 200

Checkpoints 는 `stage4_reranking/checkpoints/<model>_norm-<mode>/` 에 저장.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import TrainConfig
from .dataset import (
    QueryRerankDataset,
    QueryRerankListDataset,
    collate_queries,
    load_split_records,
)
from .loss import combined_ranking_loss
from .metrics import aggregate_metrics, evaluate_batch
from .model import BaseReranker, LinearReranker, build_model
from .splits import build_splits, load_splits, verify_no_leakage


# ═════════════════════════════════════════════════════════════════════════════
# 학습 / 평가 핵심 함수
# ═════════════════════════════════════════════════════════════════════════════


def train_one_epoch(
    model: BaseReranker,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    cfg: TrainConfig,
) -> dict[str, float]:
    """한 epoch 학습 — 모든 batch 에 대해 forward → loss → backward → step.

    Args:
        model    : LinearReranker 또는 MLPReranker
        loader   : DataLoader (train split)
        optimizer: AdamW
        device   : "cuda" or "cpu"
        cfg      : TrainConfig (temperature, pairwise_weight 등)

    Returns:
        {"loss": 평균 total loss, "listwise": ..., "pairwise": ...}
    """
    model.train()   # dropout 활성화 / batchnorm 등 학습 모드
    totals = {"loss": 0.0, "listwise": 0.0, "pairwise": 0.0}
    n_batches = 0

    for batch in loader:
        # batch dict 에서 텐서들을 GPU 로
        features = batch["features"].to(device)   # (B, 225, 13)
        labels = batch["labels"].to(device)       # (B, 225)

        # 1. gradient 0 으로 (이전 step 의 누적 방지)
        optimizer.zero_grad()

        # 2. forward — MLP/Linear 호출
        scores = model(features)                  # (B, 225)

        # 3. combined loss 계산 (listwise + λ × pairwise)
        loss_dict = combined_ranking_loss(
            scores,
            labels,
            temperature=cfg.temperature,
            pairwise_weight=cfg.pairwise_weight,
        )

        # 4. backward + step (gradient 계산 → weight 업데이트)
        loss_dict["loss"].backward()
        optimizer.step()

        # logging 용 loss 누적
        for k in totals:
            totals[k] += float(loss_dict[k].item())
        n_batches += 1

    # epoch 평균 loss 반환
    if n_batches == 0:
        return totals
    return {k: v / n_batches for k, v in totals.items()}


@torch.no_grad()
def evaluate(
    model: BaseReranker,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Valid / Test 평가 — gradient 계산 안 함 (no_grad), eval 모드.

    매 batch:
      - forward 로 점수 계산
      - evaluate_batch 로 Recall, NDCG, MRR 계산
      - loss 도 함께 logging (overfitting 모니터링용)

    Returns:
        aggregate_metrics 의 결과 + 평균 loss
    """
    model.eval()   # dropout 비활성화 / batchnorm 추론 모드
    batch_metrics = []
    totals = {"loss": 0.0, "listwise": 0.0, "pairwise": 0.0}
    n_batches = 0

    for batch in loader:
        features = batch["features"].to(device)
        labels = batch["labels"].to(device)
        scores = model(features)                  # (B, 225)
        # validation 도 loss 계산 (logging 용 — gradient 는 안 흐름)
        loss_dict = combined_ranking_loss(scores, labels)
        for k in totals:
            totals[k] += float(loss_dict[k].item())
        n_batches += 1
        # CPU 로 옮긴 다음 metric 계산 (CPU 작업이 더 빠름)
        batch_metrics.append(
            evaluate_batch(scores.cpu(), batch["paper_ids"], batch["target_ids"])
        )

    if n_batches == 0:
        return {}
    # 모든 batch metric 들을 합쳐 평균
    metrics = aggregate_metrics(batch_metrics)
    # loss 평균도 추가
    for k in totals:
        metrics[k] = totals[k] / n_batches
    return metrics


# ═════════════════════════════════════════════════════════════════════════════
# CLI 인자 파싱
# ═════════════════════════════════════════════════════════════════════════════


def _parse_args() -> argparse.Namespace:
    """CLI 인자를 받아 argparse Namespace 반환.

    인자가 명시 안 되면 None → TrainConfig 의 default 사용.
    """
    p = argparse.ArgumentParser(description="Stage 4 learnable re-ranking")
    p.add_argument(
        "--model",
        type=str,
        choices=["linear", "mlp"],
        default=None,
        help="Model type (default: from TrainConfig)",
    )
    p.add_argument(
        "--normalize",
        type=str,
        choices=["none", "all", "selective"],
        default=None,
        help="Per-query normalization mode",
    )
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--hidden-dim", type=int, default=None, help="MLP only")
    p.add_argument("--dropout", type=float, default=None, help="MLP only")
    p.add_argument("--temperature", type=float, default=None, help="Loss softmax temperature")
    p.add_argument("--pairwise-weight", type=float, default=None, help="Weight on pairwise term in combined loss")
    p.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Custom subdir name for checkpoints (e.g. 'mlp_h128_d0.1'). "
             "Used by sweep_mlp.py.",
    )
    p.add_argument("--max-queries", type=int, default=None, help="Debug cap per split")
    p.add_argument("--rebuild-splits", action="store_true",
                   help="기존 split 파일 무시하고 새로 생성")
    p.add_argument(
        "--group-aware-split",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Group queries by source paper when splitting (default: True)",
    )
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


def _apply_args_to_cfg(args: argparse.Namespace, cfg: TrainConfig) -> None:
    """argparse 결과를 TrainConfig 에 반영. None 이면 default 유지."""
    if args.model is not None:           cfg.model_type = args.model
    if args.normalize is not None:       cfg.normalize_mode = args.normalize
    if args.epochs is not None:          cfg.epochs = args.epochs
    if args.batch_size is not None:      cfg.batch_size = args.batch_size
    if args.lr is not None:              cfg.lr = args.lr
    if args.weight_decay is not None:    cfg.weight_decay = args.weight_decay
    if args.hidden_dim is not None:      cfg.hidden_dim = args.hidden_dim
    if args.dropout is not None:         cfg.dropout = args.dropout
    if args.temperature is not None:     cfg.temperature = args.temperature
    if args.pairwise_weight is not None: cfg.pairwise_weight = args.pairwise_weight
    if args.tag is not None:             cfg.run_tag = args.tag
    if args.max_queries is not None:     cfg.max_queries = args.max_queries
    if args.group_aware_split is not None: cfg.group_aware_split = args.group_aware_split
    if args.device is not None:          cfg.device = args.device


def _print_linear_weights(model: LinearReranker) -> None:
    """학습 끝나고 LinearReranker 의 feature 별 가중치 예쁘게 출력.

    effective_weight = linear.weight × affine.scale
        chain rule 로 보면 이 곱이 실제 영향력
    """
    info = model.explain_weights()
    print("\n=== Learned per-feature weights (LinearReranker) ===")
    print(f"bias = {info['bias']:+.4f}")
    print(
        f"{'feature':<22s}  {'linear_w':>10s}  {'aff_scale':>10s}  "
        f"{'aff_bias':>10s}  {'effective':>10s}"
    )
    rows = sorted(
        info["per_feature"],
        key=lambda r: abs(r["effective_weight"]),   # 영향력 절댓값 기준 내림차순
        reverse=True,
    )
    for r in rows:
        print(
            f"{r['feature']:<22s}  {r['linear_weight']:+10.4f}  "
            f"{r['affine_scale']:+10.4f}  {r['affine_bias']:+10.4f}  "
            f"{r['effective_weight']:+10.4f}"
        )


# ═════════════════════════════════════════════════════════════════════════════
# 메인 학습 함수
# ═════════════════════════════════════════════════════════════════════════════


def main() -> None:
    """학습 진입점 — argparse → split → 모델 → epoch 루프 → test 평가."""
    args = _parse_args()
    cfg = TrainConfig()
    _apply_args_to_cfg(args, cfg)

    print(
        f"Config: model={cfg.model_type}, normalize={cfg.normalize_mode}, "
        f"epochs={cfg.epochs}, batch={cfg.batch_size}, lr={cfg.lr}, "
        f"group_aware_split={cfg.group_aware_split}, device={cfg.device}"
    )

    # ─── (1) Split 로드/생성 ─────────────────────────────────────────────────
    # --rebuild-splits 면 강제로 새로 만듦. 아니면 cache 사용.
    if args.rebuild_splits:
        splits = build_splits(
            cfg.data_path, force=True, group_aware=cfg.group_aware_split
        )
    else:
        splits = load_splits(group_aware=cfg.group_aware_split)

    print(
        f"Splits: train={len(splits['train'])}, "
        f"valid={len(splits['valid'])}, test={len(splits['test'])}"
    )

    # ─── (2) Data leakage 자동 검증 ─────────────────────────────────────────
    # 같은 paper 가 여러 split 에 나타나면 WARNING
    ok, leaked = verify_no_leakage(splits)
    if not ok:
        print(
            f"WARNING: {len(leaked)} source papers appear in multiple splits "
            f"(data leakage). Consider --rebuild-splits with group-aware mode."
        )
    else:
        print("Leakage check: OK (no source paper appears in multiple splits).")

    # ─── (3) 모델 생성 ──────────────────────────────────────────────────────
    device = torch.device(cfg.device)
    model = build_model(
        model_type=cfg.model_type,
        normalize_mode=cfg.normalize_mode,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {type(model).__name__} | params: {n_params:,}")

    # ─── (4) Optimizer + DataLoader ────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    # train: 스트리밍 dataset (메모리 효율)
    train_ds = QueryRerankDataset(
        cfg.data_path, splits["train"], max_queries=cfg.max_queries
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        collate_fn=collate_queries,
        num_workers=cfg.num_workers,
    )

    # valid/test: 한 번에 메모리 로드 (epoch 마다 재사용)
    valid_records = load_split_records(
        cfg.data_path, splits["valid"], max_queries=cfg.max_queries
    )
    test_records = load_split_records(
        cfg.data_path, splits["test"], max_queries=cfg.max_queries
    )
    valid_loader = DataLoader(
        QueryRerankListDataset(valid_records),
        batch_size=cfg.batch_size,
        collate_fn=collate_queries,
        shuffle=False,
    )
    test_loader = DataLoader(
        QueryRerankListDataset(test_records),
        batch_size=cfg.batch_size,
        collate_fn=collate_queries,
        shuffle=False,
    )

    # ─── (5) 학습 루프 ──────────────────────────────────────────────────────
    ckpt_dir = cfg.checkpoint_dir()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    best_key = "Recall@10"   # best 모델 선택 기준 (top-K 정밀도 강조)
    history = []             # epoch 별 metric 기록

    for epoch in range(1, cfg.epochs + 1):
        # 한 epoch 학습
        train_losses = train_one_epoch(model, train_loader, optimizer, device, cfg)
        # valid 평가
        valid_metrics = evaluate(model, valid_loader, device)
        # best 기준 metric 추출
        score = valid_metrics.get(best_key, 0.0)

        # 학습 history 기록
        row = {"epoch": epoch, "train": train_losses, "valid": valid_metrics}
        history.append(row)

        # 로그 한 줄
        mtr = valid_metrics.get("mean_target_rank", float("nan"))
        print(
            f"Epoch {epoch}/{cfg.epochs} | "
            f"train_loss={train_losses['loss']:.4f} | "
            f"valid {best_key}={score:.4f} | "
            f"MRR={valid_metrics.get('MRR', 0):.4f} | "
            f"NDCG@10={valid_metrics.get('NDCG@10', 0):.4f} | "
            f"mean_rank={mtr:.1f}"
        )

        # best 갱신 시 checkpoint 저장 (early stopping 효과)
        if score > best_score:
            best_score = score
            ckpt = {
                "model_state": model.state_dict(),                       # weight
                "config": {k: (str(v) if isinstance(v, Path) else v)     # 설정 (Path → str)
                          for k, v in cfg.__dict__.items()},
                "epoch": epoch,
                "valid_metrics": valid_metrics,
            }
            torch.save(ckpt, ckpt_dir / "best.pt")

    # ─── (6) history 저장 ──────────────────────────────────────────────────
    with (ckpt_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # ─── (7) Best checkpoint 로 test 평가 ─────────────────────────────────
    # 학습 중 마지막 epoch 의 모델이 아니라, valid 에서 best 였던 모델로 평가
    ckpt = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    test_metrics = evaluate(model, test_loader, device)
    print("\n=== Test metrics (best checkpoint) ===")
    print(json.dumps(test_metrics, indent=2))
    with (ckpt_dir / "test_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    # ─── (8) Linear 모델이면 가중치도 dump (해석용) ────────────────────────
    if isinstance(model, LinearReranker):
        _print_linear_weights(model)
        with (ckpt_dir / "linear_weights.json").open("w", encoding="utf-8") as f:
            json.dump(model.explain_weights(), f, indent=2)


if __name__ == "__main__":
    main()
