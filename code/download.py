"""Pre-download every checkpoint and the TOFU dataset into $HF_HOME.

Run on the HPC *login node* (no GPU needed), so GPU jobs never wait on downloads.

    python code/download.py --dry-run          # only check that every ID exists on the Hub
    python code/download.py --methods NPO RMU  # download target, oracle, TOFU + those methods' candidates
    python code/download.py                    # download everything in configs/checkpoints.yaml
"""

import argparse
import os
import sys
import time
from pathlib import Path

import yaml
from huggingface_hub import model_info, snapshot_download

CONFIG = Path(__file__).resolve().parent / "configs" / "checkpoints.yaml"
SKIP_FILES = ["training_args.bin", "*.pt", "*.pth"]  # trainer leftovers we never load


def collect_models(cfg, methods):
    """Return [(label, repo_id)] for target, oracle and the requested methods' candidates."""
    models = [("target", cfg["target"]), ("oracle", cfg["oracle"])]
    for method, repo_ids in cfg["candidates"].items():
        if methods and method not in methods:
            continue
        models += [(method, r) for r in repo_ids]
    return models


def dir_size_gb(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.realpath(os.path.join(root, f)))  # follow blob symlinks
    return total / 1e9


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--methods", nargs="*", default=None, help="only these methods' candidates (default: all)")
    p.add_argument("--limit", type=int, default=None, help="only the first N models (smoke test)")
    p.add_argument("--dry-run", action="store_true", help="check IDs exist on the Hub, download nothing")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.methods:
        unknown = set(args.methods) - set(cfg["candidates"])
        if unknown:
            sys.exit(f"ERROR: unknown method(s) {sorted(unknown)}; config has {sorted(cfg['candidates'])}")

    models = collect_models(cfg, args.methods)[: args.limit]
    hf_home = os.environ.get("HF_HOME", "(unset -> ~/.cache/huggingface)")
    print(f"config  : {args.config}")
    print(f"HF_HOME : {hf_home}")
    print(f"models  : {len(models)}  (~{2.5 * len(models):.0f} GB)  dry_run={args.dry_run}")
    if not hf_home.startswith("/scratch"):
        print("WARNING: HF_HOME is not on /scratch; downloads will fill your home quota.")

    failures = []

    # 1. TOFU dataset (6 MB) + its config names, which the eval code refers to.
    if not args.dry_run:
        try:
            snapshot_download(cfg["dataset"], repo_type="dataset")
            from datasets import get_dataset_config_names
            print(f"[ok]   {cfg['dataset']} configs: {get_dataset_config_names(cfg['dataset'])}")
        except Exception as e:  # keep going so one failure doesn't hide the others
            failures.append((cfg["dataset"], repr(e)))
            print(f"[FAIL] {cfg['dataset']}: {e!r}")

    # 1b. Base model's tokenizer/config only (OpenUnlearning's model config loads the tokenizer from here).
    if not args.dry_run:
        try:
            snapshot_download(cfg["base_model"], allow_patterns=["*.json"])
            print(f"[ok]   {cfg['base_model']} tokenizer + config")
        except Exception as e:
            failures.append((cfg["base_model"], repr(e)))
            print(f"[FAIL] {cfg['base_model']}: {e!r}")

    # 2. Model checkpoints.
    for i, (label, repo_id) in enumerate(models, 1):
        t0 = time.time()
        try:
            if args.dry_run:
                model_info(repo_id)
                print(f"[{i:2d}/{len(models)}] ok    {label:8s} {repo_id}")
            else:
                path = snapshot_download(repo_id, ignore_patterns=SKIP_FILES)
                print(f"[{i:2d}/{len(models)}] ok    {label:8s} {repo_id}  "
                      f"{dir_size_gb(path):.2f} GB  {time.time() - t0:.0f}s")
        except Exception as e:
            failures.append((repo_id, repr(e)))
            print(f"[{i:2d}/{len(models)}] FAIL  {label:8s} {repo_id}: {e!r}")

    print("-" * 80)
    if failures:
        print(f"{len(failures)} FAILED:")
        for repo_id, err in failures:
            print(f"  {repo_id}: {err}")
        sys.exit(1)
    print(f"all {len(models)} models OK" + ("" if args.dry_run else " and TOFU downloaded"))


if __name__ == "__main__":
    main()
