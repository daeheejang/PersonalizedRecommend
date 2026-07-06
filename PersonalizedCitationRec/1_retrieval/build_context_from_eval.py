"""
build_context_from_eval.py

eval_dataset.json의 full_text에서 [CITE:paper_id] 패턴을 찾아
citation context dataset을 구축한다.

출력 형식:
  {"source_paper_id": "...", "context_text": "...", "cited_paper_id": "...",
   "cited_title": "...", "cited_abstract": "...", "cited_year": null}

실행:
  python build_context_from_eval.py \
      --eval-json archive3/eval_dataset.json \
      --candidates-jsonl archive3/candidates.jsonl \
      --output-jsonl 5.CitationContext/citation_context_dataset.jsonl \
      --context-window 300
"""

import argparse
import json
import re
import os
from typing import Dict, List, Optional

CITE_PATTERN = re.compile(r'\[CITE:([\w_]+)\]')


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


def extract_contexts(
    full_text: str,
    source_pid: str,
    candidates: Dict[str, Dict],
    window: int = 300,
    min_ctx_len: int = 30,
) -> List[Dict]:
    """
    full_text에서 [CITE:xxx] 패턴 찾아 주변 window 글자를 context로 추출.
    """
    results = []
    for m in CITE_PATTERN.finditer(full_text):
        cited_pid = m.group(1)
        # candidates에 없는 논문은 skip
        if cited_pid not in candidates:
            continue

        start = max(0, m.start() - window)
        end   = min(len(full_text), m.end() + window)

        # [CITE:xxx] 태그 제거한 context
        ctx = full_text[start:end]
        ctx = CITE_PATTERN.sub('', ctx).strip()

        if len(ctx) < min_ctx_len:
            continue

        cand = candidates[cited_pid]
        results.append({
            "source_paper_id": source_pid,
            "context_text":    ctx,
            "cited_paper_id":  cited_pid,
            "cited_title":     cand.get("title") or "",
            "cited_abstract":  cand.get("abstract") or "",
            "cited_year":      cand.get("year"),
        })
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
        count = 0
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
                    count += 1
        totals[split_name] = count
        print(f"{split_name}: {len(split_data):,} papers → {count:,} contexts → {out_path}")

    print(f"\n[완료] train={totals['train']:,}  val={totals['val']:,}  test={totals['test']:,}")


if __name__ == "__main__":
    main()
