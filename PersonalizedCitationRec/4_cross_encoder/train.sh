#!/bin/bash
# train.sh — PersonalizedCrossEncoder 학습 스크립트
# 실행: bash train.sh
#
# 데이터 경로는 프로젝트 루트 기준으로 설정.
# 필요에 따라 --gate-value, --negs, --epochs 조정.

set -e

CONTEXT_JSONL="../../5.CitationContext/citation_context_dataset.jsonl"
PROFILE_JSONL="../../6.AuthorProfile/author_profiles.jsonl"
CANDIDATES_JSONL="../../archive3/candidates.jsonl"
AUTHOR_MAP="../../6.AuthorProfile/author_map.json"
OUTPUT_DIR="checkpoints_gate04_neg15"

python train.py \
    --context-jsonl    "$CONTEXT_JSONL" \
    --profile-jsonl    "$PROFILE_JSONL" \
    --candidates-jsonl "$CANDIDATES_JSONL" \
    --author-map       "$AUTHOR_MAP" \
    --output-dir       "$OUTPUT_DIR" \
    --epochs     10 \
    --batch-size  4 \
    --negs       15 \
    --lr        2e-5 \
    --gate-value 0.4 \
    --ss-start   3 \
    --ss-end     8 \
    --ss-max-ratio 0.5 \
    --device cuda
