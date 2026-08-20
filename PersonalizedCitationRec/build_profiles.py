"""
build_profiles_from_context.py

citation_context_dataset.jsonl의 source_paper_id만 대상으로
저자 프로필을 빠르게 수집한다. (candidates 전체 500k 대신)

흐름:
  1. citation_context_dataset.jsonl → unique source_paper_id 수집
  2. /paper/{id}?fields=authors → author_id 추출
  3. /author/{id}/papers → 과거 논문 목록
  4. author_profiles.jsonl + author_map.json 저장

author_map.json: {source_paper_id → author_id}  (학습/추론 시 사용)

실행:
  python build_profiles_from_context.py \
      --context-jsonl 5.CitationContext/citation_context_dataset.jsonl \
      --output-jsonl  6.AuthorProfile/author_profiles.jsonl \
      --author-map    6.AuthorProfile/author_map.json \
      --api-key YOUR_KEY \
      --rps 9
"""

import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Set

BASE = "https://api.semanticscholar.org/graph/v1"
AUTHOR_PAPER_FIELDS = "paperId,title,abstract,year,fieldsOfStudy"


# ── HTTP ──────────────────────────────────────────────────────────────────────

def _get(url: str, api_key: Optional[str], timeout: int = 30) -> Any:
    req = urllib.request.Request(url, method="GET")
    req.add_header("Accept", "application/json")
    if api_key:
        req.add_header("x-api-key", api_key)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _get_retry(url: str, api_key: Optional[str], max_retry: int = 5) -> Optional[Any]:
    for attempt in range(max_retry):
        try:
            return _get(url, api_key)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = 2 ** (attempt + 1)
                print(f"  [429] wait {wait}s")
                time.sleep(wait)
            elif e.code in (404, 400):
                return None
            else:
                time.sleep(2 ** attempt)
        except Exception as exc:
            print(f"  [ERR] {exc} attempt={attempt+1}")
            time.sleep(2 ** attempt)
    return None


class RateLimiter:
    def __init__(self, rps: float):
        self.interval = 1.0 / rps
        self._last = 0.0

    def wait(self):
        now = time.monotonic()
        diff = self.interval - (now - self._last)
        if diff > 0:
            time.sleep(diff)
        self._last = time.monotonic()


def _load_set(path: str) -> Set[str]:
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return {l.strip() for l in f if l.strip()}


def _append(path: str, value: str):
    with open(path, "a", encoding="utf-8") as f:
        f.write(value + "\n")


# ── Step 1: source_paper_id 수집 ─────────────────────────────────────────────

def collect_source_ids(context_jsonl: str) -> List[str]:
    ids: Set[str] = set()
    with open(context_jsonl, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            pid = obj.get("source_paper_id")
            if pid:
                ids.add(pid)
    result = sorted(ids)
    print(f"[Step1] unique source papers: {len(result):,}")
    return result


# ── Step 2: paper → author_id ────────────────────────────────────────────────

def fetch_paper_authors(
    paper_ids: List[str],
    api_key: Optional[str],
    rl: RateLimiter,
    ck_done: str,
    ck_author_ids: str,
    author_map: Dict[str, str],
    author_map_path: str,
) -> Set[str]:
    done = _load_set(ck_done)
    author_ids: Set[str] = _load_set(ck_author_ids)
    todo = [p for p in paper_ids if p not in done]
    print(f"[Step2] paper→author  total={len(paper_ids):,}  done={len(done):,}  todo={len(todo):,}")

    # batch endpoint: 한 번에 500개씩 POST
    BATCH_SIZE = 500
    for batch_start in range(0, len(todo), BATCH_SIZE):
        batch = todo[batch_start : batch_start + BATCH_SIZE]

        def to_api_id(pid):
            if pid.startswith("arxiv_"):
                return f"ARXIV:{pid[6:]}"
            if pid.startswith("s2_"):
                return pid[3:]
            return pid

        api_batch = [to_api_id(p) for p in batch]
        url = f"{BASE}/paper/batch?fields=authors"
        payload = json.dumps({"ids": api_batch}).encode()
        req = urllib.request.Request(url, data=payload, method="POST")
        req.add_header("Content-Type", "application/json")
        req.add_header("Accept", "application/json")
        if api_key:
            req.add_header("x-api-key", api_key)

        rl.wait()
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                results = json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code == 429:
                print("  [429] wait 60s")
                time.sleep(60)
                continue
            else:
                print(f"  [HTTP {e.code}] batch 실패, 건너뜀")
                results = []
        except Exception as exc:
            print(f"  [ERR] {exc}")
            results = []

        for pid, data in zip(batch, results or []):
            if not data:
                continue
            authors = data.get("authors") or []
            if authors:
                aid = authors[0].get("authorId")
                if aid:
                    author_ids.add(aid)
                    _append(ck_author_ids, aid)
                    author_map[pid] = aid
            _append(ck_done, pid)

        done_count = batch_start + len(batch)
        print(f"  {done_count:,}/{len(todo):,}  authors={len(author_ids):,}")

        if done_count % 5000 == 0:
            with open(author_map_path, "w", encoding="utf-8") as f:
                json.dump(author_map, f, ensure_ascii=False)

    # 최종 저장
    with open(author_map_path, "w", encoding="utf-8") as f:
        json.dump(author_map, f, ensure_ascii=False)

    print(f"[Step2] 완료  unique authors={len(author_ids):,}")
    return author_ids


# ── Step 3: author → past papers ─────────────────────────────────────────────

def fetch_author_papers(
    author_ids: Set[str],
    api_key: Optional[str],
    rl: RateLimiter,
    ck_done: str,
    output_jsonl: str,
):
    done = _load_set(ck_done)
    todo = [a for a in sorted(author_ids) if a not in done]
    print(f"[Step3] author→papers  total={len(author_ids):,}  done={len(done):,}  todo={len(todo):,}")

    os.makedirs(os.path.dirname(os.path.abspath(output_jsonl)), exist_ok=True)

    for i, aid in enumerate(todo, 1):
        papers = []
        offset = 0
        while True:
            url = (
                f"{BASE}/author/{urllib.parse.quote(aid)}/papers"
                f"?fields={AUTHOR_PAPER_FIELDS}&limit=200&offset={offset}"
            )
            rl.wait()
            data = _get_retry(url, api_key)
            if not data:
                break
            batch = data.get("data") or []
            papers.extend(batch)
            if not data.get("next"):
                break
            offset = data["next"]

        record = {
            "author_id": aid,
            "papers": [
                {
                    "paper_id": p.get("paperId"),
                    "title":    p.get("title") or "",
                    "abstract": p.get("abstract") or "",
                    "year":     p.get("year"),
                    "fields":   [
                        (f.get("category") if isinstance(f, dict) else f)
                        for f in (p.get("fieldsOfStudy") or [])
                    ],
                }
                for p in papers if p.get("paperId")
            ],
        }
        with open(output_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        _append(ck_done, aid)

        if i % 100 == 0:
            print(f"  {i:,}/{len(todo):,}")

    print(f"[Step3] 완료  output={output_jsonl}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--context-jsonl", required=True)
    parser.add_argument("--output-jsonl",  default="6.AuthorProfile/author_profiles.jsonl")
    parser.add_argument("--author-map",    default="6.AuthorProfile/author_map.json")
    parser.add_argument("--checkpoint-dir",default="6.AuthorProfile/ck_context")
    parser.add_argument("--api-key",       default=None)
    parser.add_argument("--rps",           type=float, default=9.0)
    args = parser.parse_args()

    api_key = args.api_key or os.getenv("S2_API_KEY")
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    rl = RateLimiter(args.rps)

    ck_paper_done  = os.path.join(args.checkpoint_dir, "done_papers.txt")
    ck_author_ids  = os.path.join(args.checkpoint_dir, "author_ids.txt")
    ck_author_done = os.path.join(args.checkpoint_dir, "done_authors.txt")

    # author_map 기존 로드
    author_map: Dict[str, str] = {}
    if os.path.exists(args.author_map):
        with open(args.author_map, encoding="utf-8") as f:
            author_map = json.load(f)

    paper_ids  = collect_source_ids(args.context_jsonl)
    author_ids = fetch_paper_authors(
        paper_ids, api_key, rl,
        ck_paper_done, ck_author_ids,
        author_map, args.author_map,
    )
    fetch_author_papers(author_ids, api_key, rl, ck_author_done, args.output_jsonl)

    print("\n[완료]")
    with open(args.output_jsonl, encoding="utf-8") as f:
        n = sum(1 for _ in f)
    print(f"총 저자 수: {n:,}  author_map: {len(author_map):,}")


if __name__ == "__main__":
    main()
