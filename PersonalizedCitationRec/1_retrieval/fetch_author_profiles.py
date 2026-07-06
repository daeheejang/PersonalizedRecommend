"""
fetch_author_profiles.py

흐름:
  1. citation_context_dataset.jsonl 에서 source_paper_id 수집
  2. S2AG API /paper/{id} 로 author_id 획득
  3. S2AG API /author/{id}/papers 로 과거 논문 목록 획득
  4. author_profiles.jsonl 저장

체크포인트: --checkpoint-dir 에 진행 상황 저장 → 중단 후 재시작 가능

실행 예시:
  python fetch_author_profiles.py \
      --context-jsonl ../5.CitationContext/citation_context_dataset.jsonl \
      --output-jsonl  author_profiles.jsonl \
      --api-key       YOUR_KEY \
      --rps           9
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
PAPER_FIELDS = "paperId,authors"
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
                wait = 2 ** attempt
                print(f"  [429] rate-limit, wait {wait}s …")
                time.sleep(wait)
            elif e.code in (404, 400):
                return None          # 존재하지 않는 ID
            else:
                print(f"  [HTTP {e.code}] {url}")
                time.sleep(2 ** attempt)
        except Exception as exc:
            print(f"  [ERR] {exc}  attempt={attempt+1}")
            time.sleep(2 ** attempt)
    return None


# ── Rate limiter ──────────────────────────────────────────────────────────────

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


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def _load_set(path: str) -> Set[str]:
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return {l.strip() for l in f if l.strip()}


def _append_line(path: str, value: str):
    with open(path, "a", encoding="utf-8") as f:
        f.write(value + "\n")


# ── Step 1: source_paper_id 수집 ──────────────────────────────────────────────

def collect_source_paper_ids(context_jsonl: str) -> List[str]:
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
    return sorted(ids)


# ── Step 2: paper → author_ids ────────────────────────────────────────────────

def fetch_paper_authors(
    paper_ids: List[str],
    api_key: Optional[str],
    rl: RateLimiter,
    done_path: str,      # 체크포인트: 완료된 paper_id
    result_path: str,    # 체크포인트: author_id 누적
) -> Set[str]:
    done_papers = _load_set(done_path)
    author_ids: Set[str] = _load_set(result_path)

    todo = [p for p in paper_ids if p not in done_papers]
    print(f"[Step2] paper→author  total={len(paper_ids)}  done={len(done_papers)}  todo={len(todo)}")

    for i, pid in enumerate(todo, 1):
        # arxiv_2605.06289 → ARXIV:2605.06289
        s2_pid = pid.replace("arxiv_", "ARXIV:", 1) if pid.startswith("arxiv_") else pid
        url = f"{BASE}/paper/{urllib.parse.quote(s2_pid)}?fields={PAPER_FIELDS}"
        rl.wait()
        data = _get_retry(url, api_key)
        if data:
            for a in data.get("authors", []):
                aid = a.get("authorId")
                if aid and aid not in author_ids:
                    author_ids.add(aid)
                    _append_line(result_path, aid)
        _append_line(done_path, pid)

        if i % 200 == 0:
            print(f"  {i}/{len(todo)}  authors so far: {len(author_ids)}")

    print(f"[Step2] 완료  unique authors={len(author_ids)}")
    return author_ids


# ── Step 3: author → past papers ─────────────────────────────────────────────

def fetch_author_papers(
    author_ids: Set[str],
    api_key: Optional[str],
    rl: RateLimiter,
    done_path: str,      # 체크포인트: 완료된 author_id
    output_jsonl: str,
):
    done_authors = _load_set(done_path)
    todo = [a for a in sorted(author_ids) if a not in done_authors]
    print(f"[Step3] author→papers  total={len(author_ids)}  done={len(done_authors)}  todo={len(todo)}")

    os.makedirs(os.path.dirname(os.path.abspath(output_jsonl)), exist_ok=True)

    for i, aid in enumerate(todo, 1):
        # 페이지네이션: limit 200씩
        papers: List[Dict] = []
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
            batch = data.get("data", [])
            papers.extend(batch)
            if not data.get("next"):
                break
            offset = data["next"]

        record = {
            "author_id": aid,
            "papers": [
                {
                    "paper_id": p.get("paperId"),
                    "title": p.get("title") or "",
                    "abstract": p.get("abstract") or "",
                    "year": p.get("year"),
                    "fields": [
                        (f.get("category") if isinstance(f, dict) else f)
                        for f in (p.get("fieldsOfStudy") or [])
                    ],
                }
                for p in papers
                if p.get("paperId")
            ],
        }
        with open(output_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        _append_line(done_path, aid)

        if i % 100 == 0:
            print(f"  {i}/{len(todo)}  last_author={aid}  papers={len(papers)}")

    print(f"[Step3] 완료  output={output_jsonl}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--context-jsonl", required=True,
                        help="5.CitationContext/citation_context_dataset.jsonl")
    parser.add_argument("--output-jsonl",
                        default="6.AuthorProfile/author_profiles.jsonl")
    parser.add_argument("--checkpoint-dir",
                        default="6.AuthorProfile/checkpoints")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--rps", type=float, default=9.0,
                        help="requests per second (API key 있으면 9 권장)")
    args = parser.parse_args()

    api_key = args.api_key or os.getenv("S2_API_KEY")
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    rl = RateLimiter(args.rps)

    # ── Step 1
    print("[Step1] source_paper_id 수집 중 …")
    paper_ids = collect_source_paper_ids(args.context_jsonl)
    print(f"[Step1] unique source papers: {len(paper_ids)}")

    # ── Step 2
    ck_papers_done = os.path.join(args.checkpoint_dir, "done_papers.txt")
    ck_author_ids  = os.path.join(args.checkpoint_dir, "author_ids.txt")
    author_ids = fetch_paper_authors(paper_ids, api_key, rl, ck_papers_done, ck_author_ids)

    # ── Step 3
    ck_authors_done = os.path.join(args.checkpoint_dir, "done_authors.txt")
    fetch_author_papers(author_ids, api_key, rl, ck_authors_done, args.output_jsonl)

    print("\n[완료] author_profiles.jsonl 생성 완료")


if __name__ == "__main__":
    main()
