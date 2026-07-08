"""
build_context_from_eval.py

eval_dataset.json의 full_text에서 [CITE:...] 패턴을 찾아
citation context dataset을 구축한다.

[CITE:A]         → 단일 인용 citation part
[CITE:A, B, C]   → 다중 인용 citation part (마커 하나 = citation part 하나로 보존)

출력 형식:
  {"source_paper_id": "...", "citation_part_index": 0, "marker_start": 1234,
   "context_text": "...", "cited_paper_ids": ["A", "B", "C"],
   "cited_paper_ids_in_candidates": ["A", "C"], "representative_cited_paper_id": "C",
   "usable_for_training": true,
   "cited_paper_id": "C", "cited_title": "...", "cited_abstract": "...", "cited_year": null}

대표 논문(representative_cited_paper_id)은 candidates 풀에 존재하는 ID 중
sha256 기반으로 재현 가능하게 고정 선택된다 (5절 참고).

실행:
  python build_context_from_eval.py \
      --eval-json archive5/eval_dataset.json \
      --candidates-jsonl archive5/candidates.jsonl \
      --output-jsonl 5.CitationContext/citation_context_dataset.jsonl \
      --context-window 300
"""

import argparse
import hashlib
import json
import re
import os
from typing import Dict, List, Optional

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


def pick_representative(
    source_pid: str,
    citation_part_index: int,
    candidate_ids: List[str],
) -> str:
    """
    후보 풀에 존재하는 cited_paper_ids_in_candidates 중 하나를 재현 가능하게 고정 선택한다.

    - 같은 (source_pid, citation_part_index, candidate_ids) 입력이면 실행할 때마다
      항상 같은 결과를 반환해야 하므로, 프로세스마다 값이 달라지는 내장 hash()는
      사용하지 않고 hashlib.sha256으로 고정된 정수를 얻어 인덱스로 사용한다.
    - candidate_ids가 1개면 그대로 반환.
    """
    if len(candidate_ids) == 1:
        return candidate_ids[0]

    key = f"{source_pid}|{citation_part_index}|{','.join(candidate_ids)}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    idx = int(digest, 16) % len(candidate_ids)
    return candidate_ids[idx]


def extract_contexts(
    full_text: str,
    source_pid: str,
    candidates: Dict[str, Dict],
    window: int = 300,
    min_ctx_len: int = 30,
) -> List[Dict]:
    """
    full_text에서 [CITE:...] 패턴을 찾아 주변 window 글자를 context로 추출한다.

    [CITE:...] 마커 하나 = citation part 하나로 취급하며, 마커 내부에 쉼표로
    여러 paper_id가 나열되어 있어도(다중 인용) 여러 row로 쪼개지 않고 하나의
    row에 cited_paper_ids 리스트로 보존한다.

    citation_part_index는 min_ctx_len으로 걸러지는 row가 있어도 문서 내 실제
    마커 등장 순서(원본 finditer enumerate 기준)를 그대로 유지한다 — 이후
    누적 인용(Ĉ<t) 이력을 만들 때 문서상 실제 위치가 어긋나지 않게 하기 위함.
    """
    results = []
    for citation_part_index, m in enumerate(CITE_PATTERN.finditer(full_text)):
        # 마커 내부 ID: 쉼표로 분리, 공백 제거, 원본 등장 순서 그대로 보존(정렬 금지)
        cited_paper_ids = [pid.strip() for pid in m.group(1).split(",") if pid.strip()]
        if not cited_paper_ids:
            continue

        start = max(0, m.start() - window)
        end   = min(len(full_text), m.end() + window)

        # [CITE:...] 태그 제거한 context (윈도우 안의 다른 마커도 함께 제거)
        ctx = full_text[start:end]
        ctx = CITE_PATTERN.sub('', ctx).strip()

        if len(ctx) < min_ctx_len:
            continue

        cited_paper_ids_in_candidates = [pid for pid in cited_paper_ids if pid in candidates]
        usable_for_training = len(cited_paper_ids_in_candidates) > 0

        if usable_for_training:
            representative = pick_representative(source_pid, citation_part_index, cited_paper_ids_in_candidates)
            cand = candidates[representative]
            cited_title    = cand.get("title") or ""
            cited_abstract = cand.get("abstract") or ""
            cited_year     = cand.get("year")
        else:
            # 후보 풀에 하나도 없어도 row는 삭제하지 않고 원본 순서를 보존한다.
            representative = None
            cited_title    = ""
            cited_abstract = ""
            cited_year     = None

        results.append({
            "source_paper_id":               source_pid,
            "citation_part_index":           citation_part_index,
            "marker_start":                  m.start(),
            "context_text":                  ctx,
            "cited_paper_ids":                cited_paper_ids,
            "cited_paper_ids_in_candidates":  cited_paper_ids_in_candidates,
            "representative_cited_paper_id":  representative,
            "usable_for_training":           usable_for_training,
            # 기존 단수 필드를 쓰는 코드와의 호환 유지 (대표 논문 ID, 없으면 null)
            "cited_paper_id":                representative,
            "cited_title":                   cited_title,
            "cited_abstract":                cited_abstract,
            "cited_year":                    cited_year,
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
