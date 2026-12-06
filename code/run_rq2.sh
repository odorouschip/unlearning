#!/usr/bin/env bash
# RQ2 k sweep: ablate the nested top-k forget subspace, k in {1, 2, 4, 8, 16}, for each method, plus random k-dim
# subspaces as the control. ~7 min per method on an RTX 5070 (when nothing else uses the GPU).
# Each method uses the layer its RQ1 run of the same variant selected on A_dev (never B).
# Variant U (default): subspace from the unlearned model only. Variant W: white-box subspace (top PCs of the
# per-question target - unlearned shift on A_dir); needs the RQ1 W runs (run_rq1.sh W ...) first.
#
#   source env.sh && bash code/run_rq2.sh [U|W] [METHOD ...] > logs/rq2.log 2>&1
#   python code/analysis.py rq2 [--variant W]     # results/rq2[_W]_summary.csv, figures/rq2[_W]_k_sweep.png
set -euo pipefail
cd "$(dirname "$0")/.."
VARIANT=U
if [ $# -gt 0 ] && { [ "$1" = U ] || [ "$1" = W ]; }; then VARIANT=$1; shift; fi
if [ $# -gt 0 ]; then METHODS=("$@"); else METHODS=(NPO RMU SimNPO); fi
KS=(1 2 4 8 16)

for m in "${METHODS[@]}"; do
    layer=$(python - "$m" "$VARIANT" <<'PY'
import glob, json, sys
m, v = sys.argv[1], sys.argv[2]
runs = [json.load(open(p)) for p in sorted(glob.glob(f"results/ablation_{m}_{v}_k1_2*.json"))]
runs = [r for r in runs if not r["config"].get("limit") and r["layer_selection"]]
if not runs:
    sys.exit(f"no RQ1 variant {v} run with layer selection for {m}; run run_rq1.sh {v} {m} first")
print(runs[-1]["selected_layer"])
PY
)
    echo "===== $m (variant $VARIANT, layer $layer) ====="
    for k in "${KS[@]}"; do
        echo "--- k=$k  $(date +%H:%M:%S)"
        python code/ablation_attack.py --method "$m" --variant "$VARIANT" --k "$k" --layer "$layer" --tag rq2 \
            --metrics rouge prob --sets forget_B retain_eval --n-random 2
    done
done
echo "done $(date +%H:%M:%S)"
