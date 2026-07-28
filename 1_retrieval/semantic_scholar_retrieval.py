import argparse
import json
import os
import sys
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional


BASE_URL = "https://api.semanticscholar.org/graph/v1"


class SemanticScholarClient:
    """
    Semantic Scholar Graph API 최소 클라이언트.

    - 검색: /paper/search
    - 상세 조회: /paper/{paper_id}
    """

    def __init__(self, api_key: Optional[str] = None, timeout_sec: int = 20):
        self.api_key = api_key
        self.timeout_sec = timeout_sec

    def _request_json(self, path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        url = f"{BASE_URL}{path}"
        if params:
            query = urllib.parse.urlencode(params, doseq=True)
            url = f"{url}?{query}"

        req = urllib.request.Request(url=url, method="GET")
        req.add_header("Accept", "application/json")
        if self.api_key:
            req.add_header("x-api-key", self.api_key)

        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)

    def search_papers(
        self,
        query: str,
        limit: int = 50,
        offset: int = 0,
        fields: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        논문 검색(리트리벌 후보 생성).

        fields 예시:
        paperId,title,abstract,year,authors,references,citations,citationCount
        """
        if fields is None:
            fields = [
                "paperId",
                "title",
                "abstract",
                "year",
                "authors",
                "references.paperId",
                "citations.paperId",
                "citationCount",
            ]

        params = {
            "query": query,
            "limit": limit,
            "offset": offset,
            "fields": ",".join(fields),
        }
        return self._request_json("/paper/search", params=params)


def normalize_search_results(raw: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    랭킹/그래프 단계에서 쓰기 쉬운 형태로 1차 정규화.
    """
    out: List[Dict[str, Any]] = []
    for item in raw.get("data", []):
        references = [x.get("paperId") for x in item.get("references", []) if x.get("paperId")]
        citations = [x.get("paperId") for x in item.get("citations", []) if x.get("paperId")]
        authors = [a.get("name") for a in item.get("authors", []) if a.get("name")]

        out.append(
            {
                "paper_id": item.get("paperId"),
                "title": item.get("title"),
                "abstract": item.get("abstract"),
                "year": item.get("year"),
                "authors": authors,
                "references": references,
                "citations": citations,
                "citation_count": item.get("citationCount", 0),
            }
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Semantic Scholar API로 논문 후보 리트리벌"
    )
    parser.add_argument("--query", required=True, help="검색할 질의 텍스트")
    parser.add_argument("--limit", type=int, default=50, help="가져올 논문 수")
    parser.add_argument("--offset", type=int, default=0, help="페이지 오프셋")
    parser.add_argument(
        "--output",
        default="retrieval_results.json",
        help="결과 저장 파일 경로(JSON)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Semantic Scholar API Key (미입력 시 환경변수 S2_API_KEY 사용)",
    )

    args = parser.parse_args()
    api_key = args.api_key or os.getenv("S2_API_KEY")

    client = SemanticScholarClient(api_key=api_key)
    try:
        raw = client.search_papers(
            query=args.query,
            limit=args.limit,
            offset=args.offset,
        )
    except Exception as exc:
        print(f"[오류] Semantic Scholar 요청 실패: {exc}", file=sys.stderr)
        return 1

    normalized = normalize_search_results(raw)
    payload = {
        "query": args.query,
        "total": raw.get("total", len(normalized)),
        "returned": len(normalized),
        "results": normalized,
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"[완료] 저장: {args.output} (returned={len(normalized)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

