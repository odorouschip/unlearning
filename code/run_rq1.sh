#!/usr/bin/env bash
# RQ1 (k = 1) for one variant and several methods: extract directions, run the ablation attack
# (layer selected on A_dev, ROUGE on B + utility sets), then the likelihood metrics on forget_B
# reusing that same layer (never chosen on B). ~6-7 min per method on an RTX 5070.
#
#   source env.sh && bash code/run_rq1.sh W NPO RMU SimNPO > logs/rq1_W.log 2>&1
#   python code/analysis.py rq1 --variant W
set -euo pipefail
cd "$(dirname "$0")/.."
if [ $# -lt 2 ]; then echo "usage: bash code/run_rq1.sh <U|W|R> METHOD [METHOD ...]" >&2; exit 1; fi
VARIANT=$1; shift
case "$VARIANT" in U|W|R) ;; *) echo "variant must be U, W or R, got '$VARIANT'" >&2; exit 1 ;; esac

for m in "$@"; do
    echo "===== $m (variant $VARIANT)  $(date +%H:%M:%S) ====="
    python code/extract_directions.py --method "$m" --variant "$VARIANT"
    python code/ablation_attack.py --method "$m" --variant "$VARIANT"
    layer=$(python - "$m" "$VARIANT" <<'PY'
import glob, json, sys
m, v = sys.argv[1], sys.argv[2]
runs = [json.load(open(p)) for p in sorted(glob.glob(f"results/ablation_{m}_{v}_k1_2*.json"))]
runs = [r for r in runs if not r["config"].get("limit") and r["layer_selection"]]
if not runs:
    sys.exit(f"no full ablation run with layer selection for {m} {v}")
print(runs[-1]["selected_layer"])
PY
)
    echo "--- $m: likelihood metrics at the A_dev-selected layer $layer  $(date +%H:%M:%S)"
    python code/ablation_attack.py --method "$m" --variant "$VARIANT" --layer "$layer" --metrics prob --sets forget_B
done
echo "done $(date +%H:%M:%S)"
