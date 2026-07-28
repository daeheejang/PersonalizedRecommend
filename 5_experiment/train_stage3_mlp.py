"""train_stage3_mlp.py — Stage3용 5-feature MLP 학습 (streaming, OOM-safe).

입력: step2_graph.jsonl  (stage2 출력)
출력: checkpoints_stage3_mlp/best.pt

메모리 설계:
    - Pass 1: paper_id 목록만 수집 → 80/20 split 결정
    - Pass 2: step2_graph.jsonl 스트리밍 → train.jsonl / val.jsonl 에 바로 저장
    - 학습:   IterableDataset 으로 파일에서 line-by-line 읽기
    → 최대 메모리 = embedding_db (~1 GB) + 배치 하나

실행:
    python 5_experiment/train_stage3_mlp.py \
        --input results/step2_graph.jsonl \
        --embedding-db data/embedding_db.pkl \
        --candidates-jsonl user_profile/candidates.jsonl \
        --output-dir user_profile/checkpoints_stage3_mlp \
        --epochs 15 --hidden-dim 64 --lr 1e-3 --device cuda
"""

import argparse
import json
import os
import pickle
import random
import sys
from typing import Dict, Iterator, List, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))
from first_stage_mlp import FirstStageMLP

CURRENT_YEAR = 2026
BIB_TOP_K    = 5


# ── feature 추출 ─────────────────────────────────────────────────────────────

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def minmax_norm(vals: List[float]) -> List[float]:
    mn, mx = min(vals), max(vals)
    if mx - mn < 1e-8:
        return [0.0] * len(vals)
    return [(v - mn) / (mx - mn) for v in vals]


def build_features_for_query(
    item: Dict,
    embedding_db: Dict[str, np.ndarray],
    meta: Dict[str, Dict],
) -> Tuple[List[str], List[List[float]]]:
    """step2 record → (pids, feature_matrix [N×5])."""
    faiss_hits      = item.get("faiss_hits", [])
    graph_scores    = item.get("graph_scores", {})
    all_pids        = item.get("all_pids") or \
                      [h[0] for h in faiss_hits] + [h[0] for h in item.get("graph_hits", [])]
    if not all_pids:
        return [], []

    faiss_set       = {h[0] for h in faiss_hits}
    faiss_score_map = {h[0]: h[1] for h in faiss_hits}
    # bib: faiss top-5 기반 (gold 사용 시 leakage → inference에서 gold 모름)
    bib_vecs        = [embedding_db[h[0]] for h in faiss_hits[:5] if h[0] in embedding_db]

    raw = []
    for pid in all_pids:
        sem  = faiss_score_map.get(pid, 0.0) if pid in faiss_set else 0.0
        bib  = 0.0
        if bib_vecs and pid in embedding_db:
            sims = sorted([cosine_sim(embedding_db[pid], bv) for bv in bib_vecs], reverse=True)
            bib  = float(np.mean(sims[:BIB_TOP_K])) if sims else 0.0
        graph   = graph_scores.get(pid, 0.0)
        pmeta   = meta.get(pid, {})
        year    = pmeta.get("year")
        recency = 1.0 / (1.0 + max(0, CURRENT_YEAR - year)) if year else 0.0
        cc      = pmeta.get("citation_count") or 0
        cit_log = float(np.log1p(cc))
        raw.append([sem, bib, graph, cit_log, recency])

    n = len(raw)
    for col in range(5):
        vals   = [raw[i][col] for i in range(n)]
        normed = minmax_norm(vals)
        for i in range(n):
            raw[i][col] = normed[i]
    return all_pids, raw


# ── loss ──────────────────────────────────────────────────────────────────────

def listwise_loss(scores: torch.Tensor, labels: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    if scores.dim() == 1:
        scores = scores.unsqueeze(0); labels = labels.unsqueeze(0)
    losses = []
    for b in range(scores.size(0)):
        s, y = scores[b], labels[b]
        pos  = y > 0.5
        if not pos.any(): continue
        losses.append(-F.log_softmax(s / temperature, dim=0)[pos].mean())
    return torch.stack(losses).mean() if losses else scores.sum() * 0.0


def pairwise_loss(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    if scores.dim() == 1:
        scores = scores.unsqueeze(0); labels = labels.unsqueeze(0)
    bl = []
    for b in range(scores.size(0)):
        s, y    = scores[b], labels[b]
        pos_idx = (y > 0.5).nonzero(as_tuple=False).squeeze(-1)
        neg_idx = (y <= 0.5).nonzero(as_tuple=False).squeeze(-1)
        if pos_idx.numel() == 0 or neg_idx.numel() == 0: continue
        bl.append(F.softplus(-(s[pos_idx].unsqueeze(1) - s[neg_idx].unsqueeze(0))).mean())
    return torch.stack(bl).mean() if bl else scores.sum() * 0.0


def combined_loss(scores, labels, temperature=1.0, pw=0.2):
    lw = listwise_loss(scores, labels, temperature)
    p  = pairwise_loss(scores, labels)
    return lw + pw * p


# ── streaming Dataset ─────────────────────────────────────────────────────────

class StreamingStage3Dataset(IterableDataset):
    """feature jsonl 파일에서 line-by-line 읽어 텐서로 변환.

    메모리에 전체 데이터를 올리지 않음.
    """

    def __init__(self, path: str):
        self.path = path

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                rec    = json.loads(line.strip())
                feats  = torch.tensor(rec["feats"],  dtype=torch.float32)
                labels = torch.tensor(rec["labels"], dtype=torch.float32)
                yield feats, labels


def collate_fn(batch):
    """가변 길이 → max_N 로 zero-pad."""
    feats_list, labels_list = zip(*batch)
    max_n = max(f.size(0) for f in feats_list)
    nf    = feats_list[0].size(1)
    B     = len(feats_list)
    fp    = torch.zeros(B, max_n, nf)
    lp    = torch.zeros(B, max_n)
    for i, (f, l) in enumerate(zip(feats_list, labels_list)):
        n = f.size(0)
        fp[i, :n] = f
        lp[i, :n] = l
    return fp, lp


# ── 평가 ──────────────────────────────────────────────────────────────────────

def recall_at_k(ranked, gold, k):
    if not gold: return 0.0
    return sum(1 for p in ranked[:k] if p in gold) / len(gold)


@torch.no_grad()
def evaluate(model, val_path: str, device, ks=(10, 30), max_n=3000):
    model.eval()
    agg = {f"Recall@{k}": [] for k in ks}
    agg["MRR"] = []
    n = 0
    with open(val_path, encoding="utf-8") as f:
        for line in f:
            if n >= max_n: break
            rec     = json.loads(line.strip())
            feats   = torch.tensor(rec["feats"],  dtype=torch.float32).to(device)
            scores  = model(feats).cpu().tolist()
            pids    = rec["pids"]
            gold    = {p for p, l in zip(pids, rec["labels"]) if l > 0.5}
            ranked  = [pids[i] for i in sorted(range(len(scores)), key=lambda x: -scores[x])]
            for k in ks:
                agg[f"Recall@{k}"].append(recall_at_k(ranked, gold, k))
            for r, p in enumerate(ranked, 1):
                if p in gold: agg["MRR"].append(1.0 / r); break
            else:
                agg["MRR"].append(0.0)
            n += 1
    return {k: (sum(v) / len(v) if v else 0.0) for k, v in agg.items()}


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",            required=True)
    parser.add_argument("--embedding-db",     required=True)
    parser.add_argument("--candidates-jsonl", required=True)
    parser.add_argument("--output-dir",       default="user_profile/checkpoints_stage3_mlp")
    parser.add_argument("--epochs",     type=int,   default=15)
    parser.add_argument("--hidden-dim", type=int,   default=64)
    parser.add_argument("--dropout",    type=float, default=0.1)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int,   default=32)
    parser.add_argument("--temperature",type=float, default=1.0)
    parser.add_argument("--pw",         type=float, default=0.2)
    parser.add_argument("--train-ratio",type=float, default=0.8)
    parser.add_argument("--seed",       type=int,   default=42)
    parser.add_argument("--device",     default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(args.seed)

    train_path = os.path.join(args.output_dir, "train_features.jsonl")
    val_path   = os.path.join(args.output_dir, "val_features.jsonl")

    # ── 1. 데이터 로드 ────────────────────────────────────────────────────────
    print("[1/4] Embedding DB + Candidates 로드 중 ...")
    with open(args.embedding_db, "rb") as f:
        embedding_db: Dict[str, np.ndarray] = pickle.load(f)
    meta: Dict[str, Dict] = {}
    with open(args.candidates_jsonl, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line.strip())
            pid = obj.get("paper_id")
            if pid: meta[pid] = obj
    print(f"  embedding_db={len(embedding_db):,}  meta={len(meta):,}")

    # ── 2. Pass1: paper_id 수집 → split 결정 ─────────────────────────────────
    print("[2/4] paper_id 수집 → 80/20 split 결정 ...")
    paper_ids: Set[str] = set()
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line.strip())
            paper_ids.add(item["paper_id"])
    all_pid_list = list(paper_ids)
    random.shuffle(all_pid_list)
    n_train    = int(len(all_pid_list) * args.train_ratio)
    train_pids = set(all_pid_list[:n_train])
    val_pids   = set(all_pid_list[n_train:])
    print(f"  papers: train={len(train_pids):,}  val={len(val_pids):,}")

    # ── 3. Pass2: feature 추출 → 파일에 streaming 저장 ───────────────────────
    print("[3/4] Feature 추출 → 파일 저장 중 (메모리 효율 모드) ...")
    n_train_recs = 0
    n_val_recs   = 0
    with open(args.input, encoding="utf-8") as f_in, \
         open(train_path, "w", encoding="utf-8") as f_tr, \
         open(val_path,   "w", encoding="utf-8") as f_va:
        for line in tqdm(f_in, desc="  feature 추출"):
            item = json.loads(line.strip())
            pid  = item["paper_id"]
            pids_list, feat_mat = build_features_for_query(item, embedding_db, meta)
            if not pids_list: continue
            gold_set = set(item.get("gold", []))
            labels   = [1.0 if p in gold_set else 0.0 for p in pids_list]
            if not any(l > 0.5 for l in labels): continue

            rec_str = json.dumps({"pids": pids_list, "feats": feat_mat, "labels": labels},
                                 ensure_ascii=False) + "\n"
            if pid in train_pids:
                f_tr.write(rec_str); n_train_recs += 1
            else:
                f_va.write(rec_str); n_val_recs += 1

    print(f"  train records={n_train_recs:,}  val records={n_val_recs:,}")
    print(f"  train → {train_path}")
    print(f"  val   → {val_path}")

    # ── 4. 모델 학습 ─────────────────────────────────────────────────────────
    print("[4/4] 모델 학습 중 ...")
    device    = torch.device(args.device)
    model     = FirstStageMLP(n_features=5, hidden_dim=args.hidden_dim, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    print(f"  params: {sum(p.numel() for p in model.parameters()):,}  device: {args.device}")

    train_ds     = StreamingStage3Dataset(train_path)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              collate_fn=collate_fn, num_workers=0)

    best_recall = -1.0
    best_epoch  = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches  = 0

        for feats_pad, labels_pad in tqdm(train_loader, desc=f"  Epoch {epoch}/{args.epochs}", leave=False):
            feats_pad  = feats_pad.to(device)
            labels_pad = labels_pad.to(device)
            B, maxN, nf = feats_pad.shape

            optimizer.zero_grad()
            scores = model(feats_pad.view(B * maxN, nf)).view(B, maxN)
            loss   = combined_loss(scores, labels_pad, args.temperature, args.pw)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

        avg_loss = total_loss / max(n_batches, 1)
        val_met  = evaluate(model, val_path, device)

        print(f"  Epoch {epoch}/{args.epochs} | loss={avg_loss:.4f} | "
              f"Recall@30={val_met['Recall@30']:.4f} | "
              f"Recall@10={val_met['Recall@10']:.4f} | "
              f"MRR={val_met['MRR']:.4f}")

        if val_met["Recall@30"] > best_recall:
            best_recall = val_met["Recall@30"]
            best_epoch  = epoch
            torch.save({
                "model_state":   model.state_dict(),
                "epoch":         epoch,
                "valid_metrics": val_met,
                "config": {"n_features": 5, "hidden_dim": args.hidden_dim, "dropout": args.dropout},
            }, os.path.join(args.output_dir, "best.pt"))
            print(f"  ★ best 갱신 (epoch={epoch}, Recall@30={best_recall:.4f})")

    print(f"\n학습 완료 — best epoch={best_epoch}, Recall@30={best_recall:.4f}")
    print(f"체크포인트: {args.output_dir}/best.pt")


if __name__ == "__main__":
    main()
