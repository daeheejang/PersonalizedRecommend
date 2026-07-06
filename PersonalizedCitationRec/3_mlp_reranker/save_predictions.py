#!/usr/bin/env python3
"""Stage 4 학습된 MLP 로 전체 query 의 점수 계산하여 JSONL 로 저장.

[목적]
    Stage 5 의 입력으로 쓰일 `predictions.jsonl` 생성.
    Stage 5 가 매번 MLP forward 하지 않고 미리 계산된 점수를 사용 → 효율적.

[입력]
    graph/output_graph_stage3.jsonl                          ← stage4 학습 데이터와 동일
    stage4_reranking/checkpoints/<tag>/best.pt               ← 학습된 MLP 체크포인트

[출력]
    stage4_reranking/checkpoints/<tag>/predictions.jsonl
    한 줄 = 한 query, 형식:
        {
          "query_id":        "arxiv_2604.27295_02",
          "target_ids":      ["s2_..."],
          "source_paper_id": "arxiv_2604.27295",     ← Stage 5 가 query 텍스트 lookup 용
          "mlp_checkpoint":  "<체크포인트 경로>",      ← provenance
          "candidates": [
            {
              "rank":      1,                         ← MLP 점수 기준 새 rank
              "paper_id":  "...",
              "mlp_score": 0.8523,
              "is_target": true,
            },
            ...   # MLP 점수순 정렬
          ]
        }

[사용 예시]
    # 기본 (sweep winner 사용)
    python -m stage4_reranking.save_predictions

    # 특정 체크포인트 지정
    python -m stage4_reranking.save_predictions \
        --mlp stage4_reranking/checkpoints/mlp_norm-all/best.pt

    # 빠른 테스트 (100 query 만)
    python -m stage4_reranking.save_predictions --max-queries 100
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from .config import DATA_PATH, FEATURE_NAMES, CHECKPOINT_ROOT
from .features import batch_candidates_to_tensor
from .model import BaseReranker, build_model


# 기본 체크포인트 경로 — checkpoints/best.pt 가 default.
# sweep 결과로 mlp_norm-all/ 같은 subdir 생기면 그 경로로 명시 (--mlp 인자).
DEFAULT_MLP_CHECKPOINT = CHECKPOINT_ROOT / "best.pt"


def _source_paper_id(query_id: str) -> str:
    """query_id 끝의 '_NN' 제거 → source paper_id.

    예: 'arxiv_2604.27295_02' → 'arxiv_2604.27295'
    Stage 5 의 text_loader 가 같은 함수로 query_id 만들어서 정합 보장.
    """
    return query_id.rsplit("_", 1)[0]


def load_model(checkpoint_path: Path, device: str = "cuda") -> BaseReranker:
    """저장된 체크포인트에서 모델 복원.

    체크포인트는 `train.py` 가 저장한 dict 형식:
        {
          "model_state": state_dict,
          "config":      {"model_type": ..., "hidden_dim": ..., ...},
          "epoch":       n,
          "valid_metrics": {...},
        }

    config 의 model_type / hidden_dim / dropout / normalize_mode 로 build_model 호출.
    state_dict 로드.
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})

    # config 에서 모델 종류와 hyperparameter 추출 — 없으면 default
    model = build_model(
        model_type=cfg.get("model_type", "mlp"),
        normalize_mode=cfg.get("normalize_mode", "all"),
        hidden_dim=cfg.get("hidden_dim", 128),
        dropout=cfg.get("dropout", 0.1),
        n_features=len(FEATURE_NAMES),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()    # 추론 모드 (dropout 비활성)

    print(
        f"[save_predictions] loaded {type(model).__name__} "
        f"from {checkpoint_path} "
        f"(epoch {ckpt.get('epoch', '?')}, "
        f"valid_recall@10={ckpt.get('valid_metrics', {}).get('Recall@10', '?')})"
    )
    return model


@torch.no_grad()
def score_query(
    model: BaseReranker,
    candidates: list[dict],
    device: str,
) -> tuple[list[float], list[int]]:
    """한 query 의 candidates 에 대해 MLP 점수 계산.

    Args:
        candidates: candidate dict 리스트 (보통 225개)
        device: "cuda" or "cpu"

    Returns:
        (mlp_scores, sorted_idx)
            mlp_scores: float 리스트 (candidates 순서 그대로)
            sorted_idx: 점수 내림차순 인덱스 리스트
                        sorted_idx[0] = 가장 높은 점수의 candidate 인덱스
    """
    # candidates → (features, labels, paper_ids) 변환
    features, _labels, _pids = batch_candidates_to_tensor(candidates)
    features = features.to(device)

    # MLP forward — batch dim 추가 후 squeeze
    # features (n_cand, 13) → unsqueeze(0) → (1, n_cand, 13)
    # model → (1, n_cand) → squeeze(0) → (n_cand,)
    scores = model(features.unsqueeze(0)).squeeze(0)

    # 점수 내림차순 인덱스
    sorted_idx = torch.argsort(scores, descending=True).cpu().tolist()
    return scores.cpu().tolist(), sorted_idx


def save_predictions(
    mlp_path: Path,
    in_path: Path,
    out_path: Path,
    max_queries: int | None = None,
    top_save: int | None = None,
    device: str = "cuda",
    log_every: int = 1000,
) -> None:
    """전체 query 에 대해 MLP 점수 계산 후 JSONL 로 저장.

    Args:
        mlp_path   : 체크포인트 경로
        in_path    : 입력 JSONL (graph/output_graph_stage3.jsonl)
        out_path   : 출력 JSONL (predictions.jsonl)
        max_queries: 디버그용 cap. None 이면 전체.
        top_save   : 각 query 당 저장할 top-K. None 이면 전체 (225개).
                     Stage 5 는 top-100 만 쓰므로 --top-save 100 으로 파일 크기 절약 가능.
        device     : "cuda" or "cpu"
        log_every  : 진행 로그 출력 간격 (query 수)
    """
    model = load_model(mlp_path, device=device)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_seen = 0    # 처리한 query 수
    n_bad = 0     # 깨진 JSON 줄 수
    t0 = time.time()

    with in_path.open("r", encoding="utf-8") as fin, out_path.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                n_bad += 1
                continue

            candidates = rec["candidates"]
            # MLP forward — 점수 + 정렬 인덱스
            mlp_scores, sorted_idx = score_query(model, candidates, device=device)

            # ─── MLP 점수순으로 정렬한 새 candidates 리스트 ───
            # Stage 5 는 mlp_score 기준 top-K 만 보므로 정렬 필수.
            # stage-3 의 풍부한 feature 들은 다 빼고 Stage 5 가 실제로 쓰는 필드만 저장
            #   → 파일 크기 33% 절약 (top_save 100 시)
            new_cands = []
            for new_rank, orig_idx in enumerate(sorted_idx, start=1):
                c = candidates[orig_idx]
                # top_save 도달 시 끊기 (옵션)
                if top_save is not None and new_rank > top_save:
                    break
                new_cands.append({
                    "rank":      new_rank,                          # MLP 점수 기준 rank (1=top)
                    "paper_id":  c["paper_id"],
                    "mlp_score": float(mlp_scores[orig_idx]),       # 학습된 MLP 출력
                    "is_target": bool(c.get("is_target", False)),   # 정답 여부 (평가용)
                })

            # 한 query 의 output dict
            out_rec = {
                "query_id":        rec["query_id"],
                "target_ids":      rec.get("target_ids", []),
                "source_paper_id": _source_paper_id(rec["query_id"]),   # Stage 5 텍스트 lookup 용
                "mlp_checkpoint":  str(mlp_path),                       # provenance
                "candidates":      new_cands,
            }
            fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")

            n_seen += 1
            # 진행 로그
            if n_seen % log_every == 0:
                elapsed = time.time() - t0
                rate = n_seen / elapsed
                print(
                    f"  ... {n_seen:,} queries | "
                    f"{rate:.1f} q/s | "
                    f"elapsed {elapsed:.0f}s",
                    flush=True,
                )

            # 디버그용 cap
            if max_queries is not None and n_seen >= max_queries:
                break

    duration = time.time() - t0
    print(
        f"\n[save_predictions] wrote {n_seen:,} queries to {out_path} "
        f"in {duration:.1f}s "
        f"({n_seen/max(duration, 1e-6):.1f} q/s, {n_bad} bad lines skipped)"
    )


def default_output_path(mlp_path: Path) -> Path:
    """체크포인트 옆에 predictions.jsonl 위치.

    예: checkpoints/mlp_norm-all/best.pt → checkpoints/mlp_norm-all/predictions.jsonl
    """
    return mlp_path.parent / "predictions.jsonl"


def main() -> None:
    """진입점 — CLI 인자 파싱 후 save_predictions 호출."""
    parser = argparse.ArgumentParser(description="Save Stage-4 MLP predictions")
    parser.add_argument(
        "--mlp",
        type=str,
        default=str(DEFAULT_MLP_CHECKPOINT),
        help=f"체크포인트 경로 (default: sweep winner)",
    )
    parser.add_argument(
        "--in",
        dest="in_path",
        type=str,
        default=str(DATA_PATH),
        help=f"입력 JSONL (default: {DATA_PATH.name})",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="출력 JSONL 경로 (default: predictions.jsonl next to checkpoint)",
    )
    parser.add_argument("--max-queries", type=int, default=None,
                       help="디버그용 — query 수 제한")
    parser.add_argument(
        "--top-save",
        type=int,
        default=None,
        help="각 query 당 저장할 top-K. None 이면 225개 다 저장. "
             "Stage 5 는 top-100 만 보니까 --top-save 150 으로 파일 크기 33%% 절약 가능.",
    )
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    mlp_path = Path(args.mlp)
    in_path = Path(args.in_path)
    out_path = Path(args.out) if args.out else default_output_path(mlp_path)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # 시작 전 설정 출력
    print(f"MLP checkpoint : {mlp_path}")
    print(f"Input JSONL    : {in_path}")
    print(f"Output JSONL   : {out_path}")
    print(f"Device         : {device}")
    print(f"Max queries    : {args.max_queries if args.max_queries else 'all'}")
    print()

    # 파일 존재 검증
    if not mlp_path.exists():
        print(f"ERROR: MLP checkpoint not found at {mlp_path}", file=sys.stderr)
        sys.exit(1)
    if not in_path.exists():
        print(f"ERROR: input not found at {in_path}", file=sys.stderr)
        sys.exit(1)

    # 실행
    save_predictions(
        mlp_path=mlp_path,
        in_path=in_path,
        out_path=out_path,
        max_queries=args.max_queries,
        device=device,
    )


if __name__ == "__main__":
    main()
