"""
eval_ce.py — PersonalizedCrossEncoder 평가

step3_top30.jsonl (30개 후보 per slot) 기반으로 CE를 돌려
R@1, R@5, R@10, R@20 을 계산한다.

핵심 로직:
  1. slot을 paper_id별로 그룹핑 → slot_index 순 정렬
  2. 각 paper에 대해 Ĉ<t 누적 (이전 슬롯의 gold paper들)
  3. P_u: source paper 연도 이전 논문만 (시간순 필터링)
  4. CE 모델로 30개 후보 재스코어링
  5. gold가 top-30 밖이면 Recall@K = 0 (실패로 간주)
     → MLP 단과 공정한 비교를 위해 스킵하지 않음

실행:
  python eval_ce.py \
      --checkpoint   /path/to/checkpoints/best.pt \
      --step3-jsonl  /path/to/step3_top30.jsonl \
      --candidates-jsonl /path/to/candidates.jsonl \
      --profile-jsonl /path/to/author_profiles.jsonl \
      --author-map   /path/to/author_map.json \
      --device cuda
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from model   import PersonalizedCrossEncoder
from dataset import load_author_profiles, load_candidates, SPECTER2Encoder

MAX_PROFILE = 16
MAX_INDOC   = 20
TYPE_PROFILE = 0
TYPE_INDOC   = 1


def load_step3(path: str) -> List[Dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_author_map(path: str) -> Dict[str, str]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_paper_year_map(profiles: Dict[str, List[Dict]]) -> Dict[str, int]:
    year_map: Dict[str, int] = {}
    for papers in profiles.values():
        for p in papers:
            pid = p.get("paper_id")
            yr  = p.get("year")
            if pid and yr:
                year_map[pid] = int(yr)
    return year_map


def get_state(
    source_paper_id: str,
    gt_indoc: List[str],
    author_map: Dict[str, str],
    profiles: Dict[str, List[Dict]],
    paper_year_map: Dict[str, int],
    candidates: Dict[str, Dict],
    specter: SPECTER2Encoder,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """P_u (시간순 필터링) + Ĉ<t 임베딩 반환."""
    author_id = author_map.get(source_paper_id)
    profile_papers = []
    if author_id and author_id in profiles:
        src_year = paper_year_map.get(source_paper_id)
        all_profile = profiles[author_id]
        if src_year is not None:
            filtered = [p for p in all_profile
                        if p.get("year") and int(p["year"]) < src_year]
        else:
            filtered = [p for p in all_profile if p.get("year")]
        filtered.sort(key=lambda p: int(p["year"]), reverse=True)
        profile_papers = filtered[:MAX_PROFILE]

    indoc_ids = gt_indoc[:MAX_INDOC]
    embeds, types = [], []

    for paper in profile_papers:
        vec = specter.encode_paper(paper)
        embeds.append(vec)
        types.append(TYPE_PROFILE)

    for pid in indoc_ids:
        cand = candidates.get(pid)
        if cand is None:
            continue
        vec = specter.encode_paper(cand)
        embeds.append(vec)
        types.append(TYPE_INDOC)

    if not embeds:
        embeds = [np.zeros(768, dtype=np.float32)]
        types  = [TYPE_PROFILE]
        mask   = np.array([False])
    else:
        mask = np.ones(len(embeds), dtype=bool)

    return (
        np.stack(embeds).astype(np.float32),
        np.array(types, dtype=np.int64),
        mask,
    )


@torch.no_grad()
def score_slot(
    model: PersonalizedCrossEncoder,
    query: str,
    candidate_texts: List[str],
    state_embeds: np.ndarray,
    state_types:  np.ndarray,
    state_mask:   np.ndarray,
    device: torch.device,
) -> np.ndarray:
    n = len(candidate_texts)
    queries = [query] * n
    enc = model.tokenize(queries, candidate_texts, max_length=512)
    input_ids      = enc["input_ids"]     .to(device)
    attention_mask = enc["attention_mask"].to(device)

    se = torch.tensor(state_embeds).unsqueeze(0).expand(n, -1, -1).to(device)
    st = torch.tensor(state_types) .unsqueeze(0).expand(n, -1)    .to(device)
    sm = torch.tensor(state_mask)  .unsqueeze(0).expand(n, -1)    .to(device)

    return model(input_ids, attention_mask, se, st, sm).cpu().numpy()


def recall_at_k(ranked_pids: List[str], gold: str, k: int) -> float:
    return 1.0 if gold in ranked_pids[:k] else 0.0


def reciprocal_rank(ranked_pids: List[str], gold: str) -> float:
    try:
        return 1.0 / (ranked_pids.index(gold) + 1)
    except ValueError:
        return 0.0


def ndcg_at_k(ranked_pids: List[str], gold: str, k: int) -> float:
    if gold in ranked_pids[:k]:
        rank = ranked_pids.index(gold) + 1
        return 1.0 / np.log2(rank + 1)
    return 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",       required=True)
    parser.add_argument("--step3-jsonl",      required=True)
    parser.add_argument("--candidates-jsonl", required=True)
    parser.add_argument("--profile-jsonl",    required=True)
    parser.add_argument("--author-map",       required=True)
    parser.add_argument("--gate-value",       type=float, default=0.5)
    parser.add_argument("--device",           default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-slots",        type=int,   default=None)
    args = parser.parse_args()

    device = torch.device(args.device)

    print("데이터 로딩 중 …")
    rows     = load_step3(args.step3_jsonl)
    profiles = load_author_profiles(args.profile_jsonl)
    cands    = load_candidates(args.candidates_jsonl)
    amap     = load_author_map(args.author_map)
    yr_map   = build_paper_year_map(profiles)
    print(f"slots={len(rows):,}  profiles={len(profiles):,}  "
          f"candidates={len(cands):,}  author_map={len(amap):,}")

    print(f"모델 로드: {args.checkpoint}")
    model = PersonalizedCrossEncoder(gate_value=args.gate_value).to(device)
    ck = torch.load(args.checkpoint, map_location=device)
    if isinstance(ck, dict):
        state_key = next((k for k in ("model_state_dict", "model") if k in ck), None)
        model.load_state_dict(ck[state_key] if state_key else ck)
    else:
        model.load_state_dict(ck)
    model.eval()
    print(f"gate={model.gate.item():.3f}")

    print("SPECTER2 로드 중 …")
    specter = SPECTER2Encoder(device=str(device))

    paper_slots: Dict[str, list] = defaultdict(list)
    for row in rows:
        parts = row["query_id"].rsplit("__", 1)
        row["_paper_id"] = parts[0]
        row["_slot_idx"] = int(parts[1]) if len(parts) == 2 else 0
        paper_slots[parts[0]].append(row)
    for pid in paper_slots:
        paper_slots[pid].sort(key=lambda r: r["_slot_idx"])

    hits: Dict[int, List[float]] = {1: [], 5: [], 10: [], 20: []}
    mrr_list:  List[float] = []
    ndcg_list: List[float] = []
    n_slot_total      = 0
    n_slot_no_gold    = 0   # gold가 top-30 밖 (Recall@K=0으로 계산)
    n_slot_rescored   = 0   # CE 재스코어링된 슬롯

    paper_ids = sorted(paper_slots.keys())
    if args.max_slots:
        total, filtered = 0, []
        for pid in paper_ids:
            filtered.append(pid)
            total += len(paper_slots[pid])
            if total >= args.max_slots:
                break
        paper_ids = filtered

    pbar = tqdm(paper_ids, desc="평가 중", unit="paper")

    for pid in pbar:
        slot_list    = paper_slots[pid]
        indoc_accum: List[str] = []

        for row in slot_list:
            query     = row["query"]
            gold_list = row["gold"] if isinstance(row["gold"], list) else [row["gold"]]
            gold_set  = set(gold_list)
            top30     = row["top30_pids"]

            n_slot_total += 1

            # gold가 top-30 밖 → Recall@K = 0 (MLP 단이 이미 놓친 것)
            if not gold_set.intersection(top30):
                n_slot_no_gold += 1
                for k in hits:
                    hits[k].append(0.0)
                mrr_list.append(0.0)
                ndcg_list.append(0.0)
                # Ĉ<t 누적 (oracle: gold 추가)
                for g in gold_list:
                    if g not in indoc_accum and g in cands:
                        indoc_accum.append(g)
                continue

            gold = next(g for g in gold_list if g in top30)
            se, st, sm = get_state(pid, indoc_accum, amap, profiles, yr_map, cands, specter)

            cand_texts = [
                ((cands[p].get("title") or "") + " " +
                 (cands[p].get("abstract") or "")).strip()[:512]
                if p in cands else ""
                for p in top30
            ]

            scores = score_slot(model, query, cand_texts, se, st, sm, device)
            order  = np.argsort(-scores)
            ranked = [top30[i] for i in order]

            for k in hits:
                hits[k].append(recall_at_k(ranked, gold, k))
            mrr_list.append(reciprocal_rank(ranked, gold))
            ndcg_list.append(ndcg_at_k(ranked, gold, 10))
            n_slot_rescored += 1

            # Ĉ<t 누적 (oracle: gold 기반)
            for g in gold_list:
                if g not in indoc_accum and g in cands:
                    indoc_accum.append(g)

            if n_slot_rescored % 500 == 0:
                r10 = np.mean(hits[10]) if hits[10] else 0
                pbar.set_postfix({"R@10": f"{r10:.4f}", "rescored": n_slot_rescored})

    mrr  = float(np.mean(mrr_list))  if mrr_list  else 0.0
    ndcg = float(np.mean(ndcg_list)) if ndcg_list else 0.0

    print("\n" + "=" * 50)
    print(f"평가 완료  [oracle Ĉ<t]")
    print(f"  전체 슬롯:          {n_slot_total:,}")
    print(f"  CE 재스코어링:      {n_slot_rescored:,}")
    print(f"  gold 밖 (Recall=0): {n_slot_no_gold:,}  ({n_slot_no_gold/n_slot_total*100:.1f}%)")
    print("-" * 50)
    for k in [1, 5, 10, 20]:
        r = np.mean(hits[k]) if hits[k] else 0.0
        print(f"  Recall@{k:<2} = {r:.4f}")
    print(f"  MRR      = {mrr:.4f}")
    print(f"  NDCG@10  = {ndcg:.4f}")
    print("=" * 50)

    out = {
        "mode":             "oracle_indoc",
        "checkpoint":       args.checkpoint,
        "n_slots_total":    n_slot_total,
        "n_rescored":       n_slot_rescored,
        "n_gold_outside":   n_slot_no_gold,
        "recall": {f"R@{k}": float(np.mean(hits[k])) if hits[k] else 0.0
                   for k in [1, 5, 10, 20]},
        "MRR":    mrr,
        "NDCG@10": ndcg,
    }
    out_path = Path(args.checkpoint).parent / "eval_result.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"결과 저장: {out_path}")


if __name__ == "__main__":
    main()
