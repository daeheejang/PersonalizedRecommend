"""
run_ablation.py — Full Pipeline 3-way Ablation

전체 파이프라인:
  FAISS top-150 → Graph Expand(→300) → Feature Score 정렬 → CE Re-rank

조건:
  1. Baseline  : P_u 없음, Ĉ<t 없음 (순수 CE)
  2. +P_u      : 저자 프로필 반영
  3. +P_u+Ĉ<t  : 저자 프로필 + 인용 누적 반영

지표: Recall@K, NDCG@K, MRR

실행:
  python 8.Experiment/run_ablation.py \
      --checkpoint 7.Scorer/checkpoints/best.pt \
      --eval-json archive3/eval_dataset.json \
      --candidates-jsonl archive3/candidates.jsonl \
      --profile-jsonl 6.AuthorProfile/author_profiles.jsonl \
      --author-map 6.AuthorProfile/author_map.json \
      --faiss-index archive3/candidates.index \
      --id-mapping archive3/id_mapping.pkl \
      --embedding-db archive3/embedding_db.pkl \
      --citation-graph archive3/citation_graph.pkl \
      --top-k 5 10 20 \
      --output-json 8.Experiment/results.json \
      --device cuda
"""

import argparse
import json
import math
import os
import pickle
import re
import sys
import zipfile
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from tqdm import tqdm

# 7.Scorer 모듈 import
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "7.Scorer"))
from infer import PersonalizedCEInfer

CITE_PATTERN = re.compile(r'\[CITE:([\w_]+)\]')

# Feature 가중치 (기존 stage3 파이프라인과 동일)
W_SEMANTIC = 0.5
W_BIB      = 0.3
W_GRAPH    = 0.2


# ── 지표 계산 ─────────────────────────────────────────────────────────────────

def recall_at_k(ranked: List[str], gold: Set[str], k: int) -> float:
    if not gold:
        return 0.0
    return sum(1 for p in ranked[:k] if p in gold) / len(gold)


def ndcg_at_k(ranked: List[str], gold: Set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(r + 2) for r, p in enumerate(ranked[:k]) if p in gold)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / ideal if ideal > 0 else 0.0


def mrr(ranked: List[str], gold: Set[str]) -> float:
    for r, p in enumerate(ranked, 1):
        if p in gold:
            return 1.0 / r
    return 0.0


# ── 데이터 로더 ───────────────────────────────────────────────────────────────

def load_eval_dataset(path: str, max_eval: Optional[int] = None) -> List[Dict]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = list(data.values())
    else:
        data = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
    return data[:max_eval] if max_eval else data


def load_author_map(path: Optional[str]) -> Dict[str, str]:
    if not path or not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_metadata(candidates_jsonl: str) -> Dict[str, Dict]:
    """paper_id → {year, citation_count, title, abstract}"""
    meta = {}
    with open(candidates_jsonl, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            pid = obj.get("paper_id")
            if pid:
                meta[pid] = obj
    return meta


def load_citation_graph(path: str):
    """citation_graph.pkl 또는 citation_graph.zip 로드."""
    if path.endswith(".zip"):
        with zipfile.ZipFile(path, "r") as zf:
            with zf.open("citation_graph.pkl") as f:
                data = pickle.load(f)
    else:
        with open(path, "rb") as f:
            data = pickle.load(f)

    # {forward: {pid: [pid,...]}, backward: {pid: [pid,...]}} 또는
    # {pid: {references: [...], citations: [...]}} 형식 처리
    if "forward" in data and "backward" in data:
        return data["forward"], data["backward"]
    else:
        # 다른 형식이면 빈 dict 반환
        print("[경고] citation_graph 형식 미인식 → 그래프 확장 비활성화")
        return {}, {}


# ── 코사인 유사도 ─────────────────────────────────────────────────────────────

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def minmax_norm(vals: List[float]) -> List[float]:
    if not vals:
        return vals
    mn, mx = min(vals), max(vals)
    if mx - mn < 1e-8:
        return [0.0] * len(vals)
    return [(v - mn) / (mx - mn) for v in vals]


# ── FAISS + Graph 확장 ────────────────────────────────────────────────────────

def faiss_search(
    query_vec: np.ndarray,
    faiss_index,
    id_mapping: Dict[int, str],
    candidates: Dict[str, Dict],
    n_faiss: int = 150,
) -> List[Tuple[str, float]]:
    """FAISS 검색 → [(paper_id, score), ...]"""
    q = query_vec.reshape(1, -1).astype(np.float32)
    D, I = faiss_index.search(q, n_faiss * 2)  # 여유있게 검색
    hits = []
    for score, idx in zip(D[0], I[0]):
        if idx < 0:
            continue
        pid = id_mapping.get(int(idx))
        if pid and pid in candidates:
            hits.append((pid, float(score)))
        if len(hits) >= n_faiss:
            break
    return hits


def graph_expand(
    faiss_hits: List[Tuple[str, float]],
    forward: Dict,
    backward: Dict,
    candidates: Dict,
    n_graph: int = 150,
    lambda_ref: float = 1.0,
    lambda_cite: float = 0.7,
) -> Tuple[List[Tuple[str, float]], Set[str]]:
    """그래프 확장: FAISS hits → 추가 후보 [(paper_id, graph_score), ...]"""
    faiss_set = {pid for pid, _ in faiss_hits}
    graph_scores: Dict[str, float] = {}

    for pid, fscore in faiss_hits:
        for ref in forward.get(pid, []):
            if ref in candidates:
                graph_scores[ref] = graph_scores.get(ref, 0.0) + lambda_ref * fscore
        for cit in backward.get(pid, []):
            if cit in candidates:
                graph_scores[cit] = graph_scores.get(cit, 0.0) + lambda_cite * fscore

    # FAISS에 없는 것만 graph 후보로
    new_candidates = [(pid, sc) for pid, sc in graph_scores.items() if pid not in faiss_set]
    new_candidates.sort(key=lambda x: x[1], reverse=True)
    return new_candidates[:n_graph], graph_scores


def build_candidate_list(
    faiss_hits: List[Tuple[str, float]],
    graph_hits: List[Tuple[str, float]],
    graph_scores: Dict[str, float],
    embedding_db: Dict[str, np.ndarray],
    query_vec: np.ndarray,
    bib_vecs: List[np.ndarray],
    metadata: Dict[str, Dict],
    current_year: int = 2026,
    bib_top_k: int = 5,
) -> List[str]:
    """Feature score 계산 후 정렬 → paper_id 순서 반환"""
    faiss_set = {pid for pid, _ in faiss_hits}
    faiss_score_map = {pid: sc for pid, sc in faiss_hits}

    all_pids = [pid for pid, _ in faiss_hits] + [pid for pid, _ in graph_hits]
    if not all_pids:
        return []

    rows = []
    for pid in all_pids:
        # semantic score
        if pid in faiss_set:
            sem = faiss_score_map[pid]
        elif pid in embedding_db:
            sem = cosine_sim(query_vec, embedding_db[pid])
        else:
            sem = 0.0

        # bib score
        if bib_vecs and pid in embedding_db:
            pvec = embedding_db[pid]
            sims = sorted([cosine_sim(pvec, bv) for bv in bib_vecs], reverse=True)
            bib = float(np.mean(sims[:bib_top_k])) if sims else 0.0
        else:
            bib = 0.0

        # graph score
        graph = graph_scores.get(pid, 0.0)

        # recency
        meta = metadata.get(pid, {})
        year = meta.get("year")
        recency = 1.0 / (1.0 + max(0, current_year - year)) if year else 0.0

        rows.append((pid, sem, bib, graph, recency))

    # 정규화
    sem_vals   = minmax_norm([r[1] for r in rows])
    bib_vals   = minmax_norm([r[2] for r in rows])
    graph_vals = minmax_norm([r[3] for r in rows])
    rec_vals   = minmax_norm([r[4] for r in rows])

    scored = []
    for i, (pid, _, _, _, _) in enumerate(rows):
        score = (
            W_SEMANTIC * sem_vals[i]
            + W_BIB    * bib_vals[i]
            + W_GRAPH  * graph_vals[i]
            + 0.0      * rec_vals[i]   # recency는 보조 feature
        )
        scored.append((pid, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [pid for pid, _ in scored]


# ── 단일 조건 평가 루프 ───────────────────────────────────────────────────────

def run_condition(
    name: str,
    scorer: PersonalizedCEInfer,
    eval_data: List[Dict],
    author_map: Dict[str, str],
    ks: List[int],
    use_profile: bool,
    use_indoc: bool,
    # retrieval artifacts
    faiss_index,
    id_mapping: Dict[int, str],
    forward: Dict,
    backward: Dict,
    embedding_db: Dict[str, np.ndarray],
    metadata: Dict[str, Dict],
    n_faiss: int = 150,
    n_graph: int = 150,
    ce_top_k_input: int = 300,
) -> Dict:
    max_k = max(ks)
    agg: Dict[str, List[float]] = {f"Recall@{k}": [] for k in ks}
    for k in ks:
        agg[f"NDCG@{k}"] = []
    agg["MRR"] = []
    skipped = 0

    for item in tqdm(eval_data, desc=f"[{name}]"):
        source_pid = item.get("paper_id", "")
        query_text = (item.get("abstract") or item.get("title") or "").strip()[:512]
        if not query_text:
            skipped += 1
            continue

        # gold set
        refs = item.get("all_references") or []
        gold: Set[str] = set()
        for r in refs:
            pid = (r.get("paper_id") or r.get("paperId") or "") if isinstance(r, dict) else str(r)
            if pid and pid in scorer.candidates:
                gold.add(pid)
        if not gold:
            skipped += 1
            continue

        # ── 1. 쿼리 임베딩 (SPECTER2) ──
        query_vec = scorer.specter.encode([query_text])[0]  # (768,)

        # ── 2. FAISS top-150 ──
        faiss_hits = faiss_search(query_vec, faiss_index, id_mapping, scorer.candidates, n_faiss)

        # ── 3. Graph 확장 (→ +150 = 300) ──
        graph_hits, graph_scores = graph_expand(
            faiss_hits, forward, backward, scorer.candidates, n_graph
        )

        # ── 4. 참고문헌 임베딩 (bib_score용) ──
        bib_vecs = []
        for r in refs:
            rid = (r.get("paper_id") or r.get("paperId") or "") if isinstance(r, dict) else str(r)
            if rid in embedding_db:
                bib_vecs.append(embedding_db[rid])

        # ── 5. Feature score 정렬 → top-300 ──
        candidate_ids = build_candidate_list(
            faiss_hits, graph_hits, graph_scores,
            embedding_db, query_vec, bib_vecs, metadata,
        )[:ce_top_k_input]

        if not candidate_ids:
            skipped += 1
            continue

        # ── 6. 저자 ID / Ĉ<t ──
        author_id = author_map.get(source_pid) if use_profile else None
        indoc_ids = []
        if use_indoc:
            full_text = item.get("full_text") or ""
            indoc_ids = [
                m.group(1) for m in CITE_PATTERN.finditer(full_text)
                if m.group(1) in scorer.candidates
            ]

        # ── 7. CE Re-rank ──
        results = scorer.score(
            query=query_text,
            author_id=author_id,
            indoc_ids=indoc_ids,
            candidate_ids=candidate_ids,
            top_k=max_k,
        )
        ranked = [r["paper_id"] for r in results]

        # ── 8. 지표 계산 ──
        for k in ks:
            agg[f"Recall@{k}"].append(recall_at_k(ranked, gold, k))
            agg[f"NDCG@{k}"].append(ndcg_at_k(ranked, gold, k))
        agg["MRR"].append(mrr(ranked, gold))

    summary = {k: (sum(v) / len(v) if v else 0.0) for k, v in agg.items()}
    summary["n_evaluated"] = len(agg["MRR"])
    summary["n_skipped"]   = skipped
    return summary


# ── 결과 출력 ─────────────────────────────────────────────────────────────────

def print_table(results: Dict[str, Dict], ks: List[int]):
    keys = [f"Recall@{k}" for k in ks] + [f"NDCG@{k}" for k in ks] + ["MRR"]
    header = f"{'Condition':<20}" + "".join(f"{k:>12}" for k in keys)
    sep = "=" * len(header)
    print(f"\n{sep}\n{header}\n{'-'*len(header)}")
    for cond, metrics in results.items():
        row = f"{cond:<20}" + "".join(f"{metrics.get(k, 0):.4f}".rjust(12) for k in keys)
        print(row)
    print(sep)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",       required=True)
    parser.add_argument("--eval-json",        required=True)
    parser.add_argument("--candidates-jsonl", required=True)
    parser.add_argument("--profile-jsonl",    required=True)
    parser.add_argument("--author-map",       default=None)
    parser.add_argument("--faiss-index",      required=True)
    parser.add_argument("--id-mapping",       required=True)
    parser.add_argument("--embedding-db",     required=True,
                        help="archive3/embedding_db.pkl (paper_id → np.ndarray)")
    parser.add_argument("--citation-graph",   required=True,
                        help="archive3/citation_graph.pkl or .zip")
    parser.add_argument("--n-faiss",      type=int, default=150,  help="FAISS 후보 수")
    parser.add_argument("--n-graph",      type=int, default=150,  help="그래프 확장 후보 수")
    parser.add_argument("--ce-input",     type=int, default=300,  help="CE 입력 후보 수")
    parser.add_argument("--top-k",        type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--batch-size",   type=int, default=128)
    parser.add_argument("--device",       default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-eval",     type=int, default=None)
    parser.add_argument("--output-json",  default="8.Experiment/results.json")
    args = parser.parse_args()

    # ── 아티팩트 로드 ──
    print("[1/5] 모델 로드 중 …")
    scorer = PersonalizedCEInfer(
        checkpoint       = args.checkpoint,
        candidates_jsonl = args.candidates_jsonl,
        profile_jsonl    = args.profile_jsonl,
        device           = args.device,
        batch_size       = args.batch_size,
    )

    print("[2/5] FAISS 인덱스 로드 중 …")
    import faiss
    faiss_index = faiss.read_index(args.faiss_index)
    with open(args.id_mapping, "rb") as f:
        id_mapping: Dict[int, str] = pickle.load(f)
    print(f"      FAISS: {faiss_index.ntotal:,} vectors")

    print("[3/5] Citation Graph 로드 중 …")
    forward, backward = load_citation_graph(args.citation_graph)
    print(f"      forward keys: {len(forward):,}  backward keys: {len(backward):,}")

    print("[4/5] Embedding DB 로드 중 … (시간 소요)")
    with open(args.embedding_db, "rb") as f:
        embedding_db: Dict[str, np.ndarray] = pickle.load(f)
    print(f"      embedding_db: {len(embedding_db):,} papers")

    print("[5/5] 메타데이터 / 평가 데이터 로드 중 …")
    metadata  = load_metadata(args.candidates_jsonl)
    eval_data = load_eval_dataset(args.eval_json, args.max_eval)
    author_map = load_author_map(args.author_map)
    print(f"      eval_data={len(eval_data)}  author_map={len(author_map)}")

    # ── 3가지 조건 실행 ──
    conditions = [
        ("Baseline",   False, False),
        ("+P_u",       True,  False),
        ("+P_u+Ĉ<t",  True,  True ),
    ]

    all_results = {}
    for name, use_profile, use_indoc in conditions:
        print(f"\n{'='*55}")
        print(f"  조건: {name}  (profile={use_profile}  indoc={use_indoc})")
        print(f"{'='*55}")
        result = run_condition(
            name=name,
            scorer=scorer,
            eval_data=eval_data,
            author_map=author_map,
            ks=args.top_k,
            use_profile=use_profile,
            use_indoc=use_indoc,
            faiss_index=faiss_index,
            id_mapping=id_mapping,
            forward=forward,
            backward=backward,
            embedding_db=embedding_db,
            metadata=metadata,
            n_faiss=args.n_faiss,
            n_graph=args.n_graph,
            ce_top_k_input=args.ce_input,
        )
        all_results[name] = result
        print(f"  n_evaluated={result['n_evaluated']}  n_skipped={result['n_skipped']}")

    # ── 결과 출력 / 저장 ──
    print_table(all_results, args.top_k)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n결과 저장: {args.output_json}")


if __name__ == "__main__":
    main()
