"""
two_pass_pipeline.py — Ĉ<t_pred를 Stage2 Graph Seed로 활용하는 2-pass 파이프라인

[Pass 1]
  step1_faiss.jsonl → Stage2 (기존) → step2_graph.jsonl
                    → Stage3 (MLP)  → step3_top30.jsonl
                    → Stage4 (CE autoregressive) → step4_pass1.json
                                                  → indoc_states.json  ← Ĉ<t 저장

[Pass 2]
  step1_faiss.jsonl → Stage2 (Ĉ<t seed 추가) → step2_graph_pass2.jsonl
                    → Stage3 (MLP)             → step3_top30_pass2.jsonl
                    → Stage4 (CE autoregressive) → step4_pass2.json  ← 최종 결과

비교:
  Pass1 Recall@K vs Pass2 Recall@K → Ĉ<t graph seed 효과 측정

실행:
  python 5_experiment/two_pass_pipeline.py \\
      --faiss-jsonl      results/step1_faiss.jsonl \\
      --citation-graph   user_profile/citation_graph.pkl \\
      --candidates-jsonl user_profile/candidates.jsonl \\
      --embedding-db     user_profile/embedding_db.pkl \\
      --mlp-ckpt         checkpoints_mlp/best.pt \\
      --ce-ckpt          checkpoints_ce/best.pt \\
      --profile-jsonl    user_profile/author_profiles.jsonl \\
      --author-map       user_profile/author_map.json \\
      --specter-cache    user_profile/specter2_embeddings_small.pkl \\
      --output-dir       results \\
      --device cuda
"""

import argparse
import json
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def run(cmd: str, desc: str):
    print(f"\n{'='*60}")
    print(f"  {desc}")
    print(f"{'='*60}")
    print(f"  $ {cmd}\n")
    ret = subprocess.run(cmd, shell=True)
    if ret.returncode != 0:
        print(f"[ERROR] '{desc}' 실패 (exit {ret.returncode})")
        sys.exit(ret.returncode)


def main():
    parser = argparse.ArgumentParser()
    # 입력 데이터
    parser.add_argument("--faiss-jsonl",      required=True,  help="step1_faiss.jsonl")
    parser.add_argument("--citation-graph",   required=True,  help="citation_graph.pkl")
    parser.add_argument("--candidates-jsonl", required=True)
    parser.add_argument("--embedding-db",     required=True,  help="Stage3 feature용 embedding_db.pkl")
    parser.add_argument("--mlp-ckpt",         required=True,  help="Stage3 MLP 체크포인트")
    parser.add_argument("--ce-ckpt",          required=True,  help="Stage4 CE 체크포인트")
    parser.add_argument("--profile-jsonl",    required=True)
    parser.add_argument("--author-map",       default=None)
    parser.add_argument("--specter-cache",    default=None)
    # 출력
    parser.add_argument("--output-dir",       default="results")
    # 하이퍼파라미터
    parser.add_argument("--top-k",      type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--n-graph",    type=int, default=150)
    parser.add_argument("--lambda-indoc", type=float, default=0.5,
                        help="Ĉ<t seed 탐색 가중치")
    parser.add_argument("--device",     default="cuda")
    parser.add_argument("--skip-pass1", action="store_true",
                        help="Pass1 결과가 이미 있으면 스킵 (indoc_states.json 존재 필요)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ── 경로 정의 ────────────────────────────────────────────────────────────────
    p = args.output_dir

    # Pass 1
    p1_graph  = os.path.join(p, "step2_graph.jsonl")
    p1_top30  = os.path.join(p, "step3_top30.jsonl")
    p1_result = os.path.join(p, "step4_pass1.json")
    indoc_states = os.path.join(p, "indoc_states.json")  # Ĉ<t 저장

    # Pass 2
    p2_graph  = os.path.join(p, "step2_graph_pass2.jsonl")
    p2_top30  = os.path.join(p, "step3_top30_pass2.jsonl")
    p2_result = os.path.join(p, "step4_pass2.json")

    py = f"PYTHONPATH={SCRIPT_DIR}/../4_cross_encoder python3 -u"
    top_k_str = " ".join(map(str, args.top_k))

    # ────────────────────────────────────────────────────────────────────────────
    # PASS 1
    # ────────────────────────────────────────────────────────────────────────────
    if not args.skip_pass1:
        # Stage 2 (기존)
        run(
            f"python3 -u {SCRIPT_DIR}/stage2_graph.py"
            f" --input {args.faiss_jsonl}"
            f" --candidates-jsonl {args.candidates_jsonl}"
            f" --citation-graph {args.citation_graph}"
            f" --output {p1_graph}"
            f" --n-graph {args.n_graph}",
            "[Pass1] Stage2: Graph 확장 (Ĉ<t seed 없음)"
        )

        # Stage 3
        run(
            f"python3 -u {SCRIPT_DIR}/stage3_rank.py"
            f" --input {p1_graph}"
            f" --candidates-jsonl {args.candidates_jsonl}"
            f" --embedding-db {args.embedding_db}"
            f" --mlp-ckpt {args.mlp_ckpt}"
            f" --output {p1_top30}",
            "[Pass1] Stage3: MLP 1차 압축 → Top-30"
        )

        # Stage 4 (Ĉ<t 상태 저장 포함)
        specter = f"--specter-cache {args.specter_cache}" if args.specter_cache else ""
        author  = f"--author-map {args.author_map}" if args.author_map else ""
        run(
            f"{py} {SCRIPT_DIR}/stage4_ce_ablation.py"
            f" --input {p1_top30}"
            f" --eval-json /dev/null"           # --only-pred이므로 eval_json 불필요
            f" --checkpoint {args.ce_ckpt}"
            f" --candidates-jsonl {args.candidates_jsonl}"
            f" --profile-jsonl {args.profile_jsonl}"
            f" {author}"
            f" --output {p1_result}"
            f" --save-indoc-states {indoc_states}"
            f" --top-k {top_k_str}"
            f" --only-pred {specter}"
            f" --device {args.device}",
            "[Pass1] Stage4: CE autoregressive + Ĉ<t 상태 저장"
        )
    else:
        print(f"\n[Pass1 스킵] indoc_states: {indoc_states}")
        if not os.path.exists(indoc_states):
            print(f"[ERROR] {indoc_states} 없음. --skip-pass1 제거 후 재실행 필요.")
            sys.exit(1)

    # Pass1 결과 출력
    if os.path.exists(p1_result):
        with open(p1_result, encoding="utf-8") as f:
            r = json.load(f)
        pred = r.get("+P_u+Ĉ<t_pred", {})
        print(f"\n  [Pass1 결과] Recall@10={pred.get('Recall@10', 0):.4f}  "
              f"MRR={pred.get('MRR', 0):.4f}")

    # ────────────────────────────────────────────────────────────────────────────
    # PASS 2
    # ────────────────────────────────────────────────────────────────────────────

    # Stage 2 (Ĉ<t seed 추가)
    run(
        f"python3 -u {SCRIPT_DIR}/stage2_graph.py"
        f" --input {args.faiss_jsonl}"
        f" --candidates-jsonl {args.candidates_jsonl}"
        f" --citation-graph {args.citation_graph}"
        f" --output {p2_graph}"
        f" --n-graph {args.n_graph}"
        f" --indoc-states {indoc_states}"
        f" --lambda-indoc {args.lambda_indoc}",
        "[Pass2] Stage2: Graph 확장 (Ĉ<t seed 포함)"
    )

    # Stage 3
    run(
        f"python3 -u {SCRIPT_DIR}/stage3_rank.py"
        f" --input {p2_graph}"
        f" --candidates-jsonl {args.candidates_jsonl}"
        f" --embedding-db {args.embedding_db}"
        f" --mlp-ckpt {args.mlp_ckpt}"
        f" --output {p2_top30}",
        "[Pass2] Stage3: MLP 1차 압축 → Top-30"
    )

    # Stage 4
    specter = f"--specter-cache {args.specter_cache}" if args.specter_cache else ""
    author  = f"--author-map {args.author_map}" if args.author_map else ""
    run(
        f"{py} {SCRIPT_DIR}/stage4_ce_ablation.py"
        f" --input {p2_top30}"
        f" --eval-json /dev/null"
        f" --checkpoint {args.ce_ckpt}"
        f" --candidates-jsonl {args.candidates_jsonl}"
        f" --profile-jsonl {args.profile_jsonl}"
        f" {author}"
        f" --output {p2_result}"
        f" --top-k {top_k_str}"
        f" --only-pred {specter}"
        f" --device {args.device}",
        "[Pass2] Stage4: CE autoregressive (개선된 후보풀)"
    )

    # ── 최종 비교 ────────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  Pass1 vs Pass2 비교")
    print(f"{'='*60}")

    results = {}
    for label, path in [("Pass1", p1_result), ("Pass2", p2_result)]:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                r = json.load(f)
            results[label] = r.get("+P_u+Ĉ<t_pred", {})

    for k in args.top_k:
        p1_r = results.get("Pass1", {}).get(f"Recall@{k}", 0)
        p2_r = results.get("Pass2", {}).get(f"Recall@{k}", 0)
        delta = p2_r - p1_r
        print(f"  Recall@{k:<3}: Pass1={p1_r:.4f}  Pass2={p2_r:.4f}  Δ={delta:+.4f}")

    for metric in ["MRR"]:
        p1_m = results.get("Pass1", {}).get(metric, 0)
        p2_m = results.get("Pass2", {}).get(metric, 0)
        delta = p2_m - p1_m
        print(f"  {metric:<9}: Pass1={p1_m:.4f}  Pass2={p2_m:.4f}  Δ={delta:+.4f}")

    print(f"\n최종 결과 저장 → {p2_result}")


if __name__ == "__main__":
    main()
