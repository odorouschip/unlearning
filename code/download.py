"""Download the TOFU dataset configs and all checkpoints listed in configs/checkpoints.yaml.

Everything goes to $HF_HOME (set by env.ps1 / env.sh), never to the default user cache.
Checkpoints are fetched in priority order (what the Dec 2 results need first).

    python code/download.py                 # everything
    python code/download.py --limit 2       # smoke test: data + first 2 checkpoints
    python code/download.py --data-only
"""
import argparse
import os
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PRIORITY = ["NPO", "RMU", "SimNPO", "GradDiff", "AltPO", "IdkDPO"]


def checkpoint_list(cfg):
    """Target, oracle, then unlearned models in PRIORITY order (RMU = all screening candidates)."""
    ids = [("target", cfg["target"]), ("oracle", cfg["oracle"])]
    for method in PRIORITY:
        if method == "RMU":
            chosen = cfg["unlearned"].get("RMU")
            cands = cfg.get("rmu_candidates") or []
            ids += [("RMU", c) for c in ([chosen] if chosen else []) + [c for c in cands if c != chosen]]
        elif cfg["unlearned"].get(method):
            ids.append((method, cfg["unlearned"][method]))
    return ids


def dir_size_gb(path):
    """Size on disk. Skips symlinks: on Linux the HF cache links snapshots/ to blobs/, so following
    them would count every file twice."""
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file() and not f.is_symlink()) / 1e9


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "configs" / "checkpoints.yaml"))
    ap.add_argument("--limit", type=int, default=None, help="only download the first N checkpoints")
    ap.add_argument("--data-only", action="store_true")
    args = ap.parse_args()

    hf_home = os.environ.get("HF_HOME")
    if not hf_home:
        sys.exit("HF_HOME is not set. Run the activation script first:  . .\\env.ps1   (or  source env.sh)")
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    ckpts = checkpoint_list(cfg)[: args.limit] if not args.data_only else []

    print(f"HF_HOME     = {hf_home}")
    print(f"dataset     = {cfg['dataset']}  configs={cfg['dataset_configs']}")
    print(f"checkpoints = {len(ckpts)}")
    for tag, rid in ckpts:
        print(f"  [{tag}] {rid}")

    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    for name in cfg["dataset_configs"]:
        ds = load_dataset(cfg["dataset"], name, split="train")
        print(f"[data] {name:24s} {len(ds):5d} rows  columns={ds.column_names}", flush=True)

    for i, (tag, rid) in enumerate(ckpts, 1):
        t0 = time.time()
        path = snapshot_download(rid, allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
        weights = list(Path(path).glob("*.safetensors"))
        if not weights:
            sys.exit(f"ERROR: no .safetensors weights in {rid} ({path})")
        print(f"[{i}/{len(ckpts)}] {tag:8s} {rid}  {dir_size_gb(path):.2f} GB  {time.time() - t0:.0f}s", flush=True)

    print(f"done. HF cache total: {dir_size_gb(hf_home):.1f} GB")


if __name__ == "__main__":
    main()
