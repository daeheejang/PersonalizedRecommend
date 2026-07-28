"""
build_context_from_eval.py

eval_dataset.json의 full_text에서 [CITE:paper_id] 또는 [CITE:A, B, C] 패턴을
찾아 citation context dataset을 구축한다.

출력 형식 (1 marker = 1 row):
  {
    "source_paper_id":              str,
    "citation_part_index":          int,   # 논문 내 marker 등장 순서 (0-based)
    "context_text":                 str,
    "cited_paper_ids":              [str], # marker 내 모든 ID (원본 순서)
    "cited_paper_ids_in_candidates":[str], # candidates 풀 내 존재하는 ID만
    "representative_cited_paper_id":str|null,  # SHA-256 기반 고정 선택
    "usable_for_training":          bool,  # candidates 풀에 1개 이상 있을 때 True
    "cited_paper_id":               str|null,  # 구형 호환 (representative 미러)
    "cited_title":                  str,
    "cited_abstract":               str,
    "cited_year":                   int|null,
  }

실행:
  python build_context_from_eval.py \
      --eval-json archive3/eval_dataset.json \
      --candidates-jsonl archive3/candidates.jsonl \
      --output-jsonl 5.CitationContext/citation_context_dataset.jsonl \
      --context-window 300
"""

import argparse
import hashlib
import json
import os
import re
from typing import Dict, List, Optional, Tuple

# [CITE:A] 또는 [CITE:A, B, C] 형태 모두 포착
CITE_PATTERN = re.compile(r'\[CITE:([^\]]+)\]')


def load_candidates(path: str) -> Dict[str, Dict]:
    cands = {}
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


def select_representative_sha256(pids: List[str]) -> str:
    """SHA-256 기반 고정 대표 논문 선택 (실행마다 동일한 결과 재현).

    sorted(pids)를 join한 문자열의 SHA-256 해시로 인덱스를 결정.
    내장 hash()는 seed가 바뀌어 재현성 없으므로 사용하지 않음.
    """
    sorted_pids = sorted(pids)
    key = ','.join(sorted_pids)
    digest = hashlib.sha256(key.encode('utf-8')).digest()
    idx = int.from_bytes(digest[:4], 'big') % len(sorted_pids)
    return sorted_pids[idx]


def extract_contexts(
    full_text: str,
    source_pid: str,
    candidates: Dict[str, Dict],
    window: int = 300,
    min_ctx_len: int = 30,
) -> List[Dict]:
    """full_text에서 [CITE:...] 마커를 찾아 1 marker = 1 row로 반환.

    - 다중 인용 [CITE:A, B, C]도 하나의 row로 유지 (쪼개지 않음)
    - candidates 풀 미존재 row도 삭제하지 않고 usable_for_training=False로 보존
    """
    results = []
    citation_part_index = 0

    for m in CITE_PATTERN.finditer(full_text):
        # 마커 내 ID 파싱 (콤마 구분, 공백 제거)
        raw_ids = [pid.strip() for pid in m.group(1).split(',')]
        raw_ids = [pid for pid in raw_ids if pid]  # 빈 문자열 제거

        # context 추출 (마커 제거)
        start = max(0, m.start() - window)
        end   = min(len(full_text), m.end() + window)
        ctx   = full_text[start:end]
        ctx   = CITE_PATTERN.sub('', ctx).strip()

        if len(ctx) < min_ctx_len:
            citation_part_index += 1
            continue

        # candidates 필터링
        ids_in_cands = [pid for pid in raw_ids if pid in candidates]
        usable = len(ids_in_cands) > 0

        # 대표 논문 선택 (SHA-256 기반)
        rep_pid: Optional[str] = None
        rep_cand: Dict = {}
        if usable:
            rep_pid  = select_representative_sha256(ids_in_cands)
            rep_cand = candidates[rep_pid]

        results.append({
            "source_paper_id":               source_pid,
            "citation_part_index":           citation_part_index,
            "context_text":                  ctx,
            "cited_paper_ids":               raw_ids,
            "cited_paper_ids_in_candidates": ids_in_cands,
            "representative_cited_paper_id": rep_pid,
            "usable_for_training":           usable,
            # 구형 호환 필드
            "cited_paper_id":                rep_pid,
            "cited_title":                   rep_cand.get("title") or "",
            "cited_abstract":                rep_cand.get("abstract") or "",
            "cited_year":                    rep_cand.get("year"),
        })
        citation_part_index += 1

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json",        required=True)
    parser.add_argument("--candidates-jsonl", required=True)
    parser.add_argument("--output-jsonl",     required=True)
    parser.add_argument("--context-window",   type=int, default=300,
                        help="인용 앞뒤로 추출할 글자 수")
    parser.add_argument("--train-ratio", type=float, default=0.7,
                        help="학습 비율 (default 0.7)")
    parser.add_argument("--val-ratio",   type=float, default=0.15,
                        help="검증 비율 (default 0.15), 나머지는 test")
    parser.add_argument("--seed",        type=int,   default=42)
    args = parser.parse_args()

    import random
    random.seed(args.seed)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_jsonl)), exist_ok=True)

    print("candidates 로드 중 …")
    candidates = load_candidates(args.candidates_jsonl)
    print(f"candidates: {len(candidates):,}")

    print("eval_dataset 로드 중 …")
    with open(args.eval_json, encoding="utf-8") as f:
        eval_data = json.load(f)
    print(f"eval papers: {len(eval_data):,}")

    # 논문 단위 shuffle → 70/15/15 분리 (group-aware leakage 방지)
    papers = list(eval_data)
    random.shuffle(papers)
    n = len(papers)
    n_train = int(n * args.train_ratio)
    n_val   = int(n * args.val_ratio)

    train_data = papers[:n_train]
    val_data   = papers[n_train:n_train + n_val]
    test_data  = papers[n_train + n_val:]

    train_out = args.output_jsonl
    val_out   = args.output_jsonl.replace(".jsonl", "_val.jsonl")
    test_out  = args.output_jsonl.replace(".jsonl", "_test.jsonl")

    totals = {}
    for split_name, split_data, out_path in [
        ("train", train_data, train_out),
        ("val",   val_data,   val_out),
        ("test",  test_data,  test_out),
    ]:
        count_total   = 0
        count_usable  = 0
        count_multi   = 0
        with open(out_path, "w", encoding="utf-8") as f:
            for item in split_data:
                ctxs = extract_contexts(
                    item.get("full_text") or "",
                    item["paper_id"],
                    candidates,
                    window=args.context_window,
                )
                for ctx in ctxs:
                    f.write(json.dumps(ctx, ensure_ascii=False) + "\n")
                    count_total += 1
                    if ctx["usable_for_training"]:
                        count_usable += 1
                    if len(ctx["cited_paper_ids"]) > 1:
                        count_multi += 1
        totals[split_name] = (count_total, count_usable, count_multi)
        print(f"{split_name}: {len(split_data):,} papers → "
              f"{count_total:,} rows (usable={count_usable:,}, multi-cite={count_multi:,}) → {out_path}")

    print(f"\n[완료]")
    for s, (tot, use, mul) in totals.items():
        print(f"  {s}: total={tot:,}  usable={use:,}  multi-cite={mul:,}")


if __name__ == "__main__":
    main()
