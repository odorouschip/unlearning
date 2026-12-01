#!/usr/bin/env bash
# RQ2 k sweep (variant U): ablate the nested top-k forget subspace, k in {1, 2, 4, 8, 16}, for each method,
# plus random k-dim subspaces as the control. ~7 min per method on an RTX 5070.
# Each method uses the layer its RQ1 run selected on A_dev (never B).
#
#   source env.sh && bash code/run_rq2.sh [METHOD ...] > logs/rq2.log 2>&1
#   python code/analysis.py rq2          # results/rq2_summary.csv, figures/rq2_k_sweep.png
set -euo pipefail
cd "$(dirname "$0")/.."
if [ $# -gt 0 ]; then METHODS=("$@"); else METHODS=(NPO RMU SimNPO); fi
KS=(1 2 4 8 16)

for m in "${METHODS[@]}"; do
    layer=$(python - "$m" <<'PY'
import glob, json, sys
runs = [json.load(open(p)) for p in sorted(glob.glob(f"results/ablation_{sys.argv[1]}_U_k1_2*.json"))]
runs = [r for r in runs if not r["config"].get("limit") and r["layer_selection"]]
if not runs:
    sys.exit(f"no RQ1 run with layer selection for {sys.argv[1]}; run ablation_attack.py first")
print(runs[-1]["selected_layer"])
PY
)
    echo "===== $m (layer $layer) ====="
    for k in "${KS[@]}"; do
        echo "--- k=$k  $(date +%H:%M:%S)"
        python code/ablation_attack.py --method "$m" --variant U --k "$k" --layer "$layer" --tag rq2 \
            --metrics rouge prob --sets forget_B retain_eval --n-random 2
    done
done
echo "done $(date +%H:%M:%S)"
