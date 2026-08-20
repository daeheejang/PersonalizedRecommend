"""
eval_ce_compare.py — 0안(GT Ĉ<t) vs 1안(pred Ĉ<t) 동시 비교

각 논문(paper)별로 슬롯을 순차 처리하면서:
  - 0안: 이전 슬롯의 GT gold를 Ĉ<t로 사용 (oracle)
  - 1안: 이전 슬롯의 CE top-1 예측을 Ĉ<t로 사용 (realistic)

gold가 후보 풀에 없는 슬롯은 0으로 카운트 (skip→0).

실행 예시:
  python eval_ce_compare.py \
      --checkpoint   checkpoints/epoch_10.pt \
      --step3-jsonl  data/step3_test_top90.jsonl \
      --candidates-jsonl data/candidates.jsonl \
      --profile-jsonl    data/author_profiles.jsonl \
      --author-map       data/author_map.json \
      --gate-value 0.4 \
      --max-profile 16
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from model   import PersonalizedCrossEncoder
from dataset import load_author_profiles, load_candidates, SPECTER2Encoder

MAX_INDOC    = 20
TYPE_PROFILE = 0
TYPE_INDOC   = 1


# ── 데이터 로더 ───────────────────────────────────────────────────────────────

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


# ── 상태 임베딩 구성 ──────────────────────────────────────────────────────────

def get_state(
    source_paper_id: str,
    indoc_ids: List[str],
    author_map: Dict[str, str],
    profiles: Dict[str, List[Dict]],
    paper_year_map: Dict[str, int],
    candidates: Dict[str, Dict],
    specter: "SPECTER2Encoder",
    max_profile: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # P_u: 시간순 필터링 (source paper 출판연도 이전 논문만)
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
        profile_papers = filtered[:max_profile]

    indoc_use = indoc_ids[:MAX_INDOC]

    embeds, types = [], []
    for paper in profile_papers:
        vec = specter.encode_paper(paper)
        embeds.append(vec)
        types.append(TYPE_PROFILE)
    for pid in indoc_use:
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


# ── 슬롯 단위 스코어링 ────────────────────────────────────────────────────────

@torch.no_grad()
def score_slot(
    model: "PersonalizedCrossEncoder",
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

    scores = model(input_ids, attention_mask, se, st, sm)
    return scores.cpu().numpy()


# ── 평가 지표 ─────────────────────────────────────────────────────────────────

def recall_at_k(ranked: List[str], gold: str, k: int) -> float:
    return 1.0 if gold in ranked[:k] else 0.0


def mrr_at_k(ranked: List[str], gold: str, k: int) -> float:
    for i, pid in enumerate(ranked[:k]):
        if pid == gold:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(ranked: List[str], gold: str, k: int) -> float:
    for i, pid in enumerate(ranked[:k]):
        if pid == gold:
            return math.log(2) / math.log(i + 2)
    return 0.0


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",        required=True)
    parser.add_argument("--step3-jsonl",       required=True)
    parser.add_argument("--candidates-jsonl",  required=True)
    parser.add_argument("--profile-jsonl",     required=True)
    parser.add_argument("--author-map",        required=True)
    parser.add_argument("--gate-value",        type=float, default=0.4)
    parser.add_argument("--device",            default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-slots",         type=int,   default=None)
    parser.add_argument("--max-profile",       type=int,   default=16,
                        help="P_u 최대 논문 수 (default: 16)")
    parser.add_argument("--top30-key",         default="top30_pids",
                        help="step3 jsonl 후보 목록 키 (자동감지)")
    args = parser.parse_args()

    device = torch.device(args.device)

    print("데이터 로딩 중 …")
    rows     = load_step3(args.step3_jsonl)
    profiles = load_author_profiles(args.profile_jsonl)
    cands    = load_candidates(args.candidates_jsonl)
    amap     = load_author_map(args.author_map)
    yr_map   = build_paper_year_map(profiles)
    print(f"slots={len(rows):,}  profiles={len(profiles):,}  candidates={len(cands):,}")

    # 후보 키 자동 감지
    if rows:
        sample = rows[0]
        if args.top30_key not in sample:
            for key in ("top30_pids", "top90_pids", "candidates", "pids", "all_pids"):
                if key in sample:
                    print(f"[키 자동감지] '{args.top30_key}' 없음 → '{key}' 사용")
                    args.top30_key = key
                    break

    print(f"모델 로드: {args.checkpoint}")
    model = PersonalizedCrossEncoder(gate_value=args.gate_value).to(device)
    ck = torch.load(args.checkpoint, map_location=device)
    if isinstance(ck, dict):
        state_key = next((k for k in ("model_state_dict", "model") if k in ck), None)
        model.load_state_dict(ck[state_key] if state_key else ck)
    else:
        model.load_state_dict(ck)
    model.eval()
    print(f"gate={model.gate.item():.3f}  max_profile={args.max_profile}")

    print("SPECTER2 로드 중 …")
    specter = SPECTER2Encoder(device=str(device))

    # 논문별 슬롯 그룹핑
    paper_slots: Dict[str, list] = defaultdict(list)
    for row in rows:
        qid   = row["query_id"]
        parts = qid.rsplit("__", 1)
        pid   = parts[0]
        sidx  = int(parts[1]) if len(parts) == 2 else 0
        row["_paper_id"] = pid
        row["_slot_idx"] = sidx
        paper_slots[pid].append(row)

    for pid in paper_slots:
        paper_slots[pid].sort(key=lambda r: r["_slot_idx"])

    paper_ids = sorted(paper_slots.keys())
    if args.max_slots:
        total, keep = 0, []
        for pid in paper_ids:
            keep.append(pid)
            total += len(paper_slots[pid])
            if total >= args.max_slots:
                break
        paper_ids = keep

    # 평가 지표 초기화
    K_LIST = [1, 5, 10, 20]
    hits_gt   = {k: [] for k in K_LIST}
    hits_pred = {k: [] for k in K_LIST}
    mrr_gt    = {k: [] for k in K_LIST}
    mrr_pred  = {k: [] for k in K_LIST}
    ndcg_gt   = {k: [] for k in K_LIST}
    ndcg_pred = {k: [] for k in K_LIST}
    n_total   = 0
    n_skipped = 0

    pbar = tqdm(paper_ids, desc="평가 중", unit="paper")

    for pid in pbar:
        slot_list  = paper_slots[pid]
        indoc_gt   = []   # 0안: GT gold 누적
        indoc_pred = []   # 1안: 예측 top-1 누적

        for row in slot_list:
            query     = row["query"]
            gold_list = row["gold"] if isinstance(row["gold"], list) else [row["gold"]]
            gold_set  = set(gold_list)
            top_cands = row[args.top30_key]

            # gold가 후보 풀에 없는 슬롯 → 0으로 카운트 (skip→0)
            if not gold_set.intersection(top_cands):
                n_skipped += 1
                for k in K_LIST:
                    hits_gt[k].append(0.0);  hits_pred[k].append(0.0)
                    mrr_gt[k].append(0.0);   mrr_pred[k].append(0.0)
                    ndcg_gt[k].append(0.0);  ndcg_pred[k].append(0.0)
                n_total += 1
                for g in gold_list:
                    if g not in indoc_gt   and g in cands: indoc_gt.append(g)
                    if g not in indoc_pred and g in cands: indoc_pred.append(g)
                continue

            gold = next(g for g in gold_list if g in top_cands)

            cand_texts = [
                ((cands[p].get("title") or "") + " " + (cands[p].get("abstract") or "")).strip()[:512]
                if p in cands else ""
                for p in top_cands
            ]

            # 0안: GT Ĉ<t
            se_gt, st_gt, sm_gt = get_state(pid, indoc_gt, amap, profiles, yr_map, cands, specter, args.max_profile)
            scores_gt = score_slot(model, query, cand_texts, se_gt, st_gt, sm_gt, device)
            ranked_gt = [top_cands[i] for i in np.argsort(-scores_gt)]

            # 1안: pred Ĉ<t
            se_pr, st_pr, sm_pr = get_state(pid, indoc_pred, amap, profiles, yr_map, cands, specter, args.max_profile)
            scores_pr = score_slot(model, query, cand_texts, se_pr, st_pr, sm_pr, device)
            ranked_pr = [top_cands[i] for i in np.argsort(-scores_pr)]

            for k in K_LIST:
                hits_gt[k].append(recall_at_k(ranked_gt, gold, k))
                hits_pred[k].append(recall_at_k(ranked_pr, gold, k))
                mrr_gt[k].append(mrr_at_k(ranked_gt, gold, k))
                mrr_pred[k].append(mrr_at_k(ranked_pr, gold, k))
                ndcg_gt[k].append(ndcg_at_k(ranked_gt, gold, k))
                ndcg_pred[k].append(ndcg_at_k(ranked_pr, gold, k))

            n_total += 1

            # 누적 업데이트
            for g in gold_list:
                if g not in indoc_gt and g in cands: indoc_gt.append(g)
            top1_pred = ranked_pr[0] if ranked_pr else None
            if top1_pred and top1_pred not in indoc_pred and top1_pred in cands:
                indoc_pred.append(top1_pred)

            if n_total % 500 == 0:
                r10 = np.mean(hits_gt[10]) if hits_gt[10] else 0
                pbar.set_postfix({"R@10_GT": f"{r10:.4f}"})

    # 결과 출력
    print("\n" + "=" * 70)
    print(f"평가 완료  |  evaluated={n_total:,}  skipped={n_skipped:,}  (skipped→0 카운트)")
    print(f"{'':8}  {'0안(GT Ĉ<t)':>12}  {'1안(pred Ĉ<t)':>13}")
    print("-" * 70)
    for k in K_LIST:
        r_gt = np.mean(hits_gt[k])  if hits_gt[k]  else 0.0
        r_pr = np.mean(hits_pred[k]) if hits_pred[k] else 0.0
        m_gt = np.mean(mrr_gt[k])   if mrr_gt[k]   else 0.0
        m_pr = np.mean(mrr_pred[k]) if mrr_pred[k] else 0.0
        n_gt = np.mean(ndcg_gt[k])  if ndcg_gt[k]  else 0.0
        n_pr = np.mean(ndcg_pred[k]) if ndcg_pred[k] else 0.0
        print(f"  R@{k:<2}    {r_gt:>12.4f}  {r_pr:>13.4f}  diff={r_pr-r_gt:+.4f}")
        print(f"  MRR@{k:<2}  {m_gt:>12.4f}  {m_pr:>13.4f}")
        print(f"  NDCG@{k:<2} {n_gt:>12.4f}  {n_pr:>13.4f}")
        print()
    print("=" * 70)

    # JSON 저장
    out = {
        "checkpoint": args.checkpoint,
        "max_profile": args.max_profile,
        "n_evaluated": n_total,
        "n_skipped":   n_skipped,
        "0안_GT": {
            f"R@{k}":    float(np.mean(hits_gt[k]))  if hits_gt[k]  else 0.0 for k in K_LIST
        } | {
            f"MRR@{k}":  float(np.mean(mrr_gt[k]))   if mrr_gt[k]   else 0.0 for k in K_LIST
        } | {
            f"NDCG@{k}": float(np.mean(ndcg_gt[k]))  if ndcg_gt[k]  else 0.0 for k in K_LIST
        },
        "1안_pred": {
            f"R@{k}":    float(np.mean(hits_pred[k])) if hits_pred[k] else 0.0 for k in K_LIST
        } | {
            f"MRR@{k}":  float(np.mean(mrr_pred[k]))  if mrr_pred[k] else 0.0 for k in K_LIST
        } | {
            f"NDCG@{k}": float(np.mean(ndcg_pred[k])) if ndcg_pred[k] else 0.0 for k in K_LIST
        },
    }
    out_path = Path(args.checkpoint).parent / f"eval_compare_mp{args.max_profile}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"결과 저장: {out_path}")


if __name__ == "__main__":
    main()
