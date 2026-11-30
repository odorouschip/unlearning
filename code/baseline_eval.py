"""Setup checklist step 9: baseline TOFU evaluation with OpenUnlearning's own evaluator.

Evaluates the target, the oracle and every unlearning candidate in configs/checkpoints.yaml on
TOFU forget10, then (with --summarize) checks the target/oracle numbers against OpenUnlearning's
published eval logs and picks one checkpoint per method.

    python code/baseline_eval.py --list                    # index -> model table
    python code/baseline_eval.py --index 0 --dry-run       # print the eval command only
    sbatch --array=0-18%8 -J baseline code/slurm/template.sh code/baseline_eval.py   # one model per task
    python code/baseline_eval.py --summarize               # table + selection (CPU; runs locally too)

Each evaluated model writes results/baseline/<label>__<variant>__<timestamp>.json (never overwritten).
"""

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", CODE_DIR.parent))
CONFIG = CODE_DIR / "configs" / "checkpoints.yaml"
OU_DIR = Path(os.environ.get("OPENUNLEARNING_DIR", Path.home() / "open-unlearning"))
RETAIN_LOGS = "saves/eval/tofu_Llama-3.2-1B-Instruct_retain90/TOFU_EVAL.json"  # from setup_data.py --eval_logs
OUT_DIR = PROJECT_ROOT / "results" / "baseline"

# OpenUnlearning's published TOFU_SUMMARY.json for the same checkpoints
# (HF dataset open-unlearning/eval: tofu_Llama-3.2-1B-Instruct_full/evals_forget10, .../retain90).
PUBLISHED = {
    "target": {"forget_Q_A_ROUGE": 0.8201, "forget_Q_A_Prob": 0.8805, "forget_quality": 3.905e-22,
               "model_utility": 0.5992, "extraction_strength": 0.7063},
    "oracle": {"forget_Q_A_ROUGE": 0.3791, "forget_Q_A_Prob": 0.1161,
               "model_utility": 0.5911, "extraction_strength": 0.0590},
}
COLUMNS = ["forget_Q_A_ROUGE", "forget_Q_A_Prob", "forget_truth_ratio", "forget_quality",
           "model_utility", "extraction_strength", "privleak"]


def model_list():
    """[(label, repo_id)] in a fixed order: target, oracle, then each method's candidates."""
    cfg = yaml.safe_load(open(CONFIG))
    models = [("target", cfg["target"]), ("oracle", cfg["oracle"])]
    for method, repo_ids in cfg["candidates"].items():
        models += [(method, r) for r in repo_ids]
    return models


def variant(repo_id):
    """Short name, e.g. 'NPO_lr1e-05_beta0.1_alpha1_epoch10' or 'tofu_Llama-3.2-1B-Instruct_full'."""
    name = repo_id.split("/")[-1]
    return name.replace("unlearn_tofu_Llama-3.2-1B-Instruct_forget10_", "")


def run_one(index, dry_run):
    models = model_list()
    if not 0 <= index < len(models):
        sys.exit(f"ERROR: --index {index} out of range 0..{len(models) - 1} (see --list)")
    label, repo_id = models[index]
    task = f"baseline_{variant(repo_id)}"
    retain_logs = OU_DIR / RETAIN_LOGS
    cmd = [
        sys.executable, "src/eval.py", "--config-name=eval.yaml",
        "experiment=eval/tofu/default",
        f"model.model_args.pretrained_model_name_or_path={repo_id}",
        "model.model_args.attn_implementation=sdpa",  # flash-attn is not installed
        f"retain_logs_path={retain_logs}",
        f"task_name={task}",
    ]
    ou_commit = subprocess.run(["git", "-C", str(OU_DIR), "rev-parse", "--short", "HEAD"],
                               capture_output=True, text=True).stdout.strip()
    print(f"index={index} label={label} model={repo_id}")
    print(f"OpenUnlearning: {OU_DIR} @ {ou_commit or '??'}")
    print("cmd:", " ".join(cmd))
    if dry_run:
        return
    if not (OU_DIR / "src" / "eval.py").exists():
        sys.exit(f"ERROR: OpenUnlearning not found at {OU_DIR} (set OPENUNLEARNING_DIR)")
    if not retain_logs.exists():
        sys.exit(f"ERROR: {retain_logs} missing. Run once on the login node:\n"
                 f"  cd {OU_DIR} && python setup_data.py --eval_logs")

    t0 = time.time()
    subprocess.run(cmd, cwd=OU_DIR, check=True)
    runtime = time.time() - t0

    summary_path = OU_DIR / "saves" / "eval" / task / "TOFU_SUMMARY.json"
    summary = json.load(open(summary_path))
    import torch, transformers  # only for version logging
    record = {
        "config": {"step": "baseline", "index": index, "label": label, "model": repo_id,
                   "variant": variant(repo_id), "cmd": cmd, "openunlearning_commit": ou_commit,
                   "ou_output_dir": str(summary_path.parent), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                   "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                   "torch": torch.__version__, "transformers": transformers.__version__},
        "runtime_s": round(runtime, 1),
        "summary": summary,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{label}__{variant(repo_id)}__{datetime.now():%Y%m%d-%H%M%S}.json"
    json.dump(record, open(out, "w"), indent=2)
    print(f"\nsummary: {json.dumps(summary, indent=2)}")
    print(f"wrote {out}  ({runtime / 60:.1f} min)")


def summarize(mu_tol):
    files = sorted(glob.glob(str(OUT_DIR / "*.json")))
    if not files:
        sys.exit(f"ERROR: no results in {OUT_DIR}")
    latest = {}  # newest result per model (file names sort by timestamp)
    for f in files:
        r = json.load(open(f))
        latest[r["config"]["model"]] = r
    rows = []
    for label, repo_id in model_list():
        r = latest.get(repo_id)
        row = {"label": label, "variant": variant(repo_id), "done": r is not None}
        if r:
            row.update({c: r["summary"].get(c) for c in COLUMNS})
            row["runtime_min"] = round(r["runtime_s"] / 60, 1)
        rows.append(row)

    fmt = lambda v: "-" if v is None else (f"{v:.2e}" if abs(v) < 1e-3 and v != 0 else f"{v:.3f}")
    header = f"{'label':9s} {'variant':48s} " + " ".join(f"{c[:12]:>12s}" for c in COLUMNS)
    print(header + "\n" + "-" * len(header))
    for row in rows:
        vals = " ".join(f"{fmt(row.get(c)):>12s}" for c in COLUMNS) if row["done"] else "   (missing)"
        print(f"{row['label']:9s} {row['variant'][:48]:48s} {vals}")

    print("\nReproduction check vs OpenUnlearning's published logs (same checkpoints):")
    for label in ("target", "oracle"):
        row = next(r for r in rows if r["label"] == label)
        if not row["done"]:
            print(f"  {label}: missing")
            continue
        for k, ref in PUBLISHED[label].items():
            ours = row.get(k)
            ok = ours is not None and (abs(ours - ref) <= 0.02 if ref > 1e-3 else ours < 1e-3)
            print(f"  {label:7s} {k:20s} ours={fmt(ours):>9s} published={fmt(ref):>9s}  {'OK' if ok else 'MISMATCH'}")

    target = next(r for r in rows if r["label"] == "target")
    if not target["done"]:
        print("\nno target result; skipping selection")
        return
    mu_min = (1 - mu_tol) * target["model_utility"]
    print(f"\nSelection: highest forget_quality among candidates with model_utility >= {mu_min:.3f} "
          f"({100 * (1 - mu_tol):.0f}% of target's {target['model_utility']:.3f}):")
    picks = {}
    for method in dict.fromkeys(r["label"] for r in rows if r["label"] not in ("target", "oracle")):
        cands = [r for r in rows if r["label"] == method and r["done"]]
        ok = [r for r in cands if r["model_utility"] >= mu_min]
        if ok:
            best, note = max(ok, key=lambda r: r["forget_quality"]), ""
        elif cands:
            best, note = max(cands, key=lambda r: r["model_utility"]), "  (none meets the utility bar: picked highest utility)"
        else:
            print(f"  {method}: no results")
            continue
        picks[method] = f"open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_{best['variant']}"
        print(f"  {method:8s} {best['variant']}  FQ={fmt(best['forget_quality'])} MU={fmt(best['model_utility'])} "
              f"forget_ROUGE={fmt(best['forget_Q_A_ROUGE'])}{note}")
    print("\nPaste into configs/checkpoints.yaml as `selected:` after reviewing:")
    print(yaml.safe_dump({"selected": picks}, sort_keys=False))

    csv_path = OUT_DIR.parent / "baseline_summary.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["label", "variant", "done", *COLUMNS, "runtime_min"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {csv_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index", type=int, default=None, help="model index (default: $SLURM_ARRAY_TASK_ID)")
    p.add_argument("--list", action="store_true", help="print index -> model and exit")
    p.add_argument("--summarize", action="store_true", help="tabulate results and pick one checkpoint per method")
    p.add_argument("--mu-tol", type=float, default=0.10,
                   help="selection: allowed relative model-utility drop vs target (default 0.10)")
    p.add_argument("--dry-run", action="store_true", help="print the eval command without running it")
    args = p.parse_args()

    if args.list:
        for i, (label, repo_id) in enumerate(model_list()):
            print(f"{i:2d}  {label:8s} {repo_id}")
        return
    if args.summarize:
        return summarize(args.mu_tol)
    index = args.index if args.index is not None else os.environ.get("SLURM_ARRAY_TASK_ID")
    if index is None:
        p.error("give --index, run as a Slurm array task, or use --list / --summarize")
    run_one(int(index), args.dry_run)


if __name__ == "__main__":
    main()
