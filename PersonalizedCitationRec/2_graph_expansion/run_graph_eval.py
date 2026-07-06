#!/usr/bin/env python3
"""
run_graph_eval.py — Stage 2 그래프 확장 배치 평가 실행

stage2_graph.py 를 래핑한 편의 스크립트.
전체 eval_dataset에 대해 FAISS(150) → 그래프 확장(225)까지 수행하고
Gold Recall@300, 그래프 커버리지를 측정한다.

실행:
  python 2_graph_expansion/run_graph_eval.py \
      --input results/step1_faiss.jsonl \
      --candidates-jsonl data/candidates.jsonl \
      --citation-graph data/citation_graph.zip \
      --output results/step2_graph.jsonl
"""
import subprocess, sys

if __name__ == "__main__":
    # Delegate to stage2_graph.py
    import os
    script = os.path.join(os.path.dirname(__file__), "..", "5_experiment", "stage2_graph.py")
    sys.exit(subprocess.call([sys.executable, script] + sys.argv[1:]))
