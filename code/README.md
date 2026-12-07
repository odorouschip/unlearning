# Abliterating the Forget: Is LLM Unlearning Linearly Reversible?

CS 6316 (Machine Learning, UVA) course project. We attack TOFU-unlearned Llama-3.2-1B-Instruct
checkpoints (OpenUnlearning) with abliteration-style directional ablation and measure how much
"forgotten" knowledge comes back.

## Setup (Linux / WSL2, bash)

Tested on WSL2 Ubuntu 22.04 (Windows 10 host), Python 3.10.12, NVIDIA RTX 5070 (12 GB),
PyTorch 2.11.0+cu128. Everything lives inside the project folder; nothing is installed system-wide.

```bash
# from the project root (the folder that contains code/ and env.sh)
python3 -m venv .venv
source env.sh                     # activates .venv, points all caches into ./cache
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r code/requirements.txt

# OpenUnlearning evaluator (its own requirements pin torch 2.9.1 + deepspeed, so install without deps)
git clone https://github.com/locuslab/open-unlearning.git external/open-unlearning
git -C external/open-unlearning checkout a69a1d6     # the version we used
python -m pip install --no-deps --ignore-requires-python -e external/open-unlearning

hf auth login                     # AFTER env.sh, so the token is stored in ./cache/huggingface
python code/download.py           # TOFU + all checkpoints in configs/checkpoints.yaml (~30 GB)
```

Run `source env.sh` in every new terminal before running anything. It sets, for that terminal only:
`HF_HOME`, `ARTIFACT_DIR`, `PIP_CACHE_DIR`, `TORCH_HOME`, `MPLCONFIGDIR`, `XDG_CACHE_HOME`, `PROJECT_ROOT`.

## Scripts

| Script | Purpose |
|---|---|
| `download.py` | Download TOFU configs and checkpoints into `$HF_HOME` |
| `models.py` | Load checkpoints (bf16, SDPA), OpenUnlearning's TOFU chat prompt, greedy generation |
| `smoke_test.py` | Setup check: answer a few forget10 questions with one model |
| `data.py` | TOFU loading, the seeded author-level A/B split (`data/split.json`), and the refusal-control prompts (`data/refusal_prompts.json`) |
| `evaluate.py` | ROUGE-L recall with bootstrap CIs on split B and utility sets (fallback evaluator) |
| `reverse_abliteration.py` | Stretch goal: remove the forget-set direction from the target's weights and save it as a new "unlearned" model |
| `official_eval.py` | Cross-check: OpenUnlearning's own TOFU evaluator on split B, optionally with the RQ1 ablation attached |
| `select_checkpoints.py` | Pick one checkpoint variant per method from screen runs on forget_A + retain_screen |
| `hooks.py` | Residual-stream capture at the last prompt token; directional ablation at every layer and position |
| `test_hooks.py` | Checks the hooks (direction removed everywhere; equal to weight orthogonalization) |
| `extract_directions.py` | Per-layer difference-of-means directions: variant U or W from split A, or R (refusal control: harmful minus harmless instructions) |
| `ablation_attack.py` | Layer selection on A_dev, then ablation vs. random-direction control on split B |
| `analysis.py` | Tables and figures (`rq1`: recovery with paired bootstrap CIs, bar charts; `rq2`: k sweep; `cosines`: U vs W directions; `rq3`: relearning curves, Spearman vs. ablation; `rq3-seeds`: mean ± sd and Spearman over relearning seeds; `xcheck`: our evaluator vs. OpenUnlearning's) |
| `run_rq1.sh` | RQ1 for one variant: directions, ablation attack (ROUGE), likelihood metrics at the same layer |
| `run_rq2.sh` | RQ2 k sweep for one variant (U or W) and several methods |
| `relearning_attack.py` | RQ3 relearning attack: LoRA fine-tune on split A, evaluate split B at several step budgets |
| `run_rq3.sh` | RQ3 relearning attack for the oracle control and every unlearned method |
| `slide_figures.py` | Presentation versions of the figures (large fonts, no titles or footnotes) in `figures/slides/`, from the summary CSVs |

Reproduce the checkpoint choice and the baseline:

```bash
python code/data.py
python code/evaluate.py --models target oracle candidates:NPO candidates:RMU --sets forget_A retain_screen --tag screen
python code/evaluate.py --models candidates:SimNPO candidates:GradDiff candidates:AltPO candidates:IdkDPO --sets forget_A retain_screen --tag screen
python code/select_checkpoints.py
python code/evaluate.py --models target oracle NPO RMU SimNPO GradDiff AltPO IdkDPO --tag baseline
```

RQ1 (about 4 min per method on an RTX 5070):

```bash
python code/test_hooks.py --model target --limit 8
for m in NPO RMU; do   # or: bash code/run_rq1.sh U NPO RMU SimNPO GradDiff AltPO IdkDPO
  python code/extract_directions.py --method $m --variant U
  python code/ablation_attack.py --method $m --variant U
done
# likelihood metrics (answer prob, truth ratio, truth preferred) for the same conditions, ~2 min per method
python code/evaluate.py --models target oracle --sets forget_B --metrics prob --tag baseline_prob
python code/ablation_attack.py --method NPO --variant U --layer 9 --metrics prob --sets forget_B
python code/ablation_attack.py --method RMU --variant U --layer 5 --metrics prob --sets forget_B
python code/analysis.py rq1 --methods NPO RMU      # results/rq1_*summary.csv, figures/rq1_bar.png, rq1_truth.png
```
(`--layer` reuses the layer each method's ROUGE run selected on A_dev, so B is never used for a choice.)

RQ1 with the white-box direction (variant W: target minus unlearned on A_dir), ~6-7 min per method:

```bash
bash code/run_rq1.sh W NPO RMU SimNPO > logs/rq1_W.log 2>&1
python code/analysis.py rq1 --methods NPO RMU SimNPO --variant W   # results/rq1_W_*.csv, figures/rq1_W_*.png
python code/analysis.py cosines                                     # results/direction_cosines.csv
```
(`run_rq1.sh U ...` does the same for variant U.)

Refusal-direction control (variant R, brief 6.2 control b): the refusal direction of Arditi et al. (mean activation on
harmful minus harmless instructions, computed on each unlearned model; no TOFU data), ablated exactly like U and W,
layer chosen on A_dev. The prompts are 128 + 128 instructions sampled (seed 42) from the train splits in Arditi et
al.'s public repo; `data/refusal_prompts.json` is included, and can be rebuilt with:

```bash
mkdir -p /tmp/refusal_dl && for f in harmful_train harmless_train; do
  curl -sS -o /tmp/refusal_dl/$f.json https://raw.githubusercontent.com/andyrdt/refusal_direction/9d852fae1a9121c78b29142de733cb1340770cc3/dataset/splits/$f.json; done
python code/data.py --refusal-from /tmp/refusal_dl                  # -> data/refusal_prompts.json
bash code/run_rq1.sh R NPO RMU SimNPO GradDiff AltPO IdkDPO > logs/rq1_R.log 2>&1
python code/analysis.py rq1 --methods NPO RMU SimNPO GradDiff AltPO IdkDPO --variant R   # results/rq1_R_*.csv
```

RQ2 k sweep (nested top-k subspace, k = 1, 2, 4, 8, 16, with random k-dim subspaces as control; ~7 min per method):

```bash
bash code/run_rq2.sh NPO RMU SimNPO > logs/rq2.log 2>&1
python code/analysis.py rq2 --methods NPO RMU SimNPO GradDiff AltPO IdkDPO   # results/rq2_summary.csv, figures/rq2_k_sweep.png
bash code/run_rq2.sh W NPO RMU SimNPO GradDiff AltPO IdkDPO > logs/rq2_W.log 2>&1   # white-box subspace (needs RQ1 W)
python code/analysis.py rq2 --methods NPO RMU SimNPO GradDiff AltPO IdkDPO --variant W   # results/rq2_W_summary.csv
```

RQ3 relearning attack (LoRA rank 16 on all linear layers, lr 1e-4, batch 8, on forget_A; evaluated on forget_B
at 0/10/25/50/100 steps; the relearned oracle is the control; ~5 min per model when the GPU is not shared):

```bash
python code/relearning_attack.py --method NPO --limit 16 --steps 2 5     # smoke test
bash code/run_rq3.sh 0 > logs/rq3_s0.log 2>&1                           # seed 0: oracle + all 6 methods
python code/analysis.py rq3 --seed 0 --step 50   # results/rq3_*_s0.csv, figures/rq3_relearn_curves_s0.png, rq3_scatter_s0.png
bash code/run_rq3.sh 1 > logs/rq3_s1.log 2>&1; bash code/run_rq3.sh 2 > logs/rq3_s2.log 2>&1   # 2 more seeds
python code/analysis.py rq3 --seed 1; python code/analysis.py rq3 --seed 2
python code/analysis.py rq3-seeds --seeds 0 1 2   # results/rq3_seeds012_curves.csv, rq3_seeds012_spearman.csv
```
(`analysis.py rq3` needs the RQ1 variant U runs for the ablation side of the correlation.)

Stretch goal, reverse abliteration as unlearning (the target with its forget-set direction projected out of the
weights, saved to `$ARTIFACT_DIR/models/RevAbl` and registered as method `RevAbl`; ~4 min):

```bash
python code/reverse_abliteration.py --limit 8       # smoke test (saves models/RevAbl_limit8; delete it afterwards)
python code/reverse_abliteration.py                 # results/revabl_selection_*.json
python code/evaluate.py --models RevAbl --tag revabl_baseline
python code/evaluate.py --models RevAbl --sets forget_B --metrics prob --tag revabl_baseline_prob
```

Evaluator cross-check with OpenUnlearning's own TOFU evaluator (200 new tokens; needs the RQ1 U and W runs;
about 47 min for the baselines and 70 min for the ablated models, because RMU, GradDiff and IdkDPO rarely stop
before 200 tokens):

```bash
python code/official_eval.py --models target --limit 24 --tag smoke                   # smoke test
python code/official_eval.py --models target --full --tag envcheck                    # vs. OpenUnlearning's published log
python code/official_eval.py --models target oracle NPO RMU SimNPO GradDiff AltPO IdkDPO --tag xcheck_base > logs/official_base.log 2>&1
python code/official_eval.py --models NPO RMU SimNPO GradDiff AltPO IdkDPO --ablate U W --tag xcheck_ablate > logs/official_ablate.log 2>&1
python code/analysis.py xcheck     # results/xcheck_{summary,recovery,agreement}.csv, figures/xcheck_scatter.png
```

Presentation figures (after the analyses above): `python code/slide_figures.py` -> `figures/slides/*.png`.

Run one GPU job at a time: two jobs sharing the RTX 5070 each ran 5-10x slower.

Every script takes `--limit N` for a quick smoke test.

## Undo / uninstall

Delete the project folder (`rm -rf ~/unlearning`). That removes the virtual environment (`.venv/`),
all downloaded models, datasets and the Hugging Face token (`cache/`), and all intermediates
(`artifacts/`). Nothing was installed or configured outside it: no apt packages, no `~/.bashrc`
edits, no global environment variables, no background services. (WSL's virtual disk does not shrink
on its own after deleting files; that is a WSL property, not something this project changes.)
