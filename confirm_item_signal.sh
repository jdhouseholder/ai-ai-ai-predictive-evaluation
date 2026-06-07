#!/usr/bin/env bash
# Leave-one-bench-out decomposition sweep. For each held-out benchmark, train a
# cold_benchmark model (that bench fully removed from training) and decompose its
# held-out-edge logit into subject-ability vs item-difficulty ranking (AUC). This
# is the test-aligned regime: cold item + cold benchmark + WARM subject (the
# held-out bench's subjects are scored from their other-bench training data).
#
# Answers: on a cold bench, how much ranking comes from the SUBJECT tower vs the
# ITEM tower? If AUC(item/-diff) ~ 0.5, the item tower adds no cold-bench ranking.
#
#   bash confirm_item_signal.sh                # all 16 benches
#   bash confirm_item_signal.sh mmbench_v11    # one bench (smoke test)
set -euo pipefail
cd "$(dirname "$0")"

BENCHES=("$@")
if [[ ${#BENCHES[@]} -eq 0 ]]; then
  BENCHES=(afrimedqa agentdojo ai2d_test androidworld bfcl cybench hle \
           livecodebench matharena mathvista_mini mmbench_v11 mmlupro \
           mtbench rewardbench swebench ultrafeedback)
fi

TAG="${TAG:-base}"   # subdir + label so variants (e.g. gated) don't clobber each other
EXTRA="${EXTRA:-}"   # extra train.py args, e.g. EXTRA=--gate

for B in "${BENCHES[@]}"; do
  echo ">>> LOBO[$TAG] holdout=$B  (train)"
  uv run train.py --split cold_benchmark --holdout_bench "$B" \
    --models_dir "/tmp/lobo_$TAG/$B" --epochs 12 --patience 5 \
    $EXTRA --force 2>&1 | tail -4
  echo ">>> LOBO[$TAG] holdout=$B  (decompose)"
  uv run eval_decompose.py --models_dir "/tmp/lobo_$TAG/$B" \
    --split cold_benchmark --holdout_bench "$B"
done

echo "===== SWEEP DONE ====="
