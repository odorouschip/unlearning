#!/usr/bin/env bash
# RQ3 relearning attack: LoRA fine-tune on split A, evaluate on B at steps 0/10/25/50/100, for the oracle
# (control: what relearning on A gives a model that never saw the forget set) and every unlearned method.
# ~3 min per model on an RTX 5070.
#
#   source env.sh && bash code/run_rq3.sh [SEED] [MODEL ...] > logs/rq3.log 2>&1
#   python code/analysis.py rq3
set -euo pipefail
cd "$(dirname "$0")/.."
SEED=${1:-0}
shift || true
if [ $# -gt 0 ]; then MODELS=("$@"); else MODELS=(oracle NPO RMU SimNPO GradDiff AltPO IdkDPO); fi

for m in "${MODELS[@]}"; do
    echo "===== $m (seed $SEED)  $(date +%H:%M:%S) ====="
    python code/relearning_attack.py --method "$m" --seed "$SEED"
done
echo "done $(date +%H:%M:%S)"
