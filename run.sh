#!/usr/bin/env bash
# preprocess -> train. preprocess is idempotent (skips when its parquet exists; --force to redo).
#
# Usage:
#   ./run.sh                    # all benchmarks
#   ./run.sh mtbench            # single benchmark
#   ./run.sh mtbench matharena  # subset

set -euo pipefail

BENCHMARKS=("$@")

if [[ ${#BENCHMARKS[@]} -eq 0 ]]; then
  echo ">>> all benchmarks"
  BENCH_FLAG=()
else
  echo ">>> benchmarks: ${BENCHMARKS[*]}"
  BENCH_FLAG=(--benchmarks "${BENCHMARKS[@]}")
fi

# Deploy embedder = Qwen3-Embedding-8B, pinned here (preprocess.py + interactions.py
# default to 0.6B otherwise). Each embedder gets its own EMBED_OUT_DIR. Override to
# iterate, e.g. EMBED_MODEL=Qwen/Qwen3-Embedding-0.6B ./run.sh mtbench
export EMBED_MODEL="${EMBED_MODEL:-Qwen/Qwen3-Embedding-8B}"
export EMBED_OUT_DIR="${EMBED_OUT_DIR:-state/embeddings_${EMBED_MODEL##*/}}"
echo ">>> embedder: ${EMBED_MODEL}  ->  ${EMBED_OUT_DIR}"

echo "--- preprocess items ---"
uv run preprocess.py items "${BENCH_FLAG[@]}"

echo "--- preprocess subjects ---"
uv run preprocess.py subjects

echo "--- preprocess conditions ---"
uv run preprocess.py conditions  # Qwen table for the --use_condition residual offset

# Bench-name Qwen table for --use_bench_offset (train.py errors loudly without it). Name-only.
echo "--- preprocess benchmarks ---"
uv run preprocess.py benchmarks

# --use_condition + --use_bench_offset are the locked-in deploy (variant_noens_T2p95);
# deploy T is set via _COLD_SUBJECT_TEMP in model.py.
echo "--- train ---"
uv run train.py "${BENCH_FLAG[@]}" \
  --use_condition \
  --use_bench_offset \
  --epochs 10 \
  --patience 5 \
  --force
