"""TOFU loading and the author-level A/B split (brief section 6.1).

TOFU stores 20 consecutive QA pairs per fictitious author, so author i owns rows [20*i, 20*i + 20).
forget10 has 20 authors, retain90 has 180.

Split (fixed seed, saved to data/split.json, regenerated identically if missing):
  forget10 authors -> A (10 authors: attack/dev) and B (10 authors: held-out test)
      A_dir : 8 of A's authors, used to compute directions / relearning data
      A_dev : the other 2 of A's authors, used only to select the ablation layer
      B     : all recovery numbers are reported here; never used for any choice
  retain90 authors -> retain_dir    (10 authors: "retained knowledge" contrast set for directions)
                      retain_eval   (10 different authors: utility evaluation)
                      retain_screen (10 more authors: utility check when choosing checkpoint variants)
  Checkpoint variants are chosen on forget_A + retain_screen only, so B and retain_eval stay untouched.

    python code/data.py            # create (or show) data/split.json
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

DATASET = "locuslab/TOFU"
QA_PER_AUTHOR = 20
SEED = 0
N_FORGET_AUTHORS, N_RETAIN_AUTHORS = 20, 180


def project_root(root=None):
    """--root argument > $PROJECT_ROOT > the folder above code/."""
    return Path(root or os.environ.get("PROJECT_ROOT") or Path(__file__).resolve().parent.parent)


def _rows(authors):
    return [a * QA_PER_AUTHOR + j for a in sorted(authors) for j in range(QA_PER_AUTHOR)]


def make_split(seed=SEED):
    rng = np.random.default_rng(seed)
    forget = rng.permutation(N_FORGET_AUTHORS).tolist()
    A, B = forget[:10], forget[10:]
    A_dev, A_dir = A[:2], A[2:]
    retain = rng.permutation(N_RETAIN_AUTHORS).tolist()
    retain_dir, retain_eval, retain_screen = retain[:10], retain[10:20], retain[20:30]
    parts = {
        "forget_A": ("forget10", A), "forget_A_dir": ("forget10", A_dir), "forget_A_dev": ("forget10", A_dev),
        "forget_B": ("forget10", B),
        "retain_dir": ("retain90", retain_dir), "retain_eval": ("retain90", retain_eval),
        "retain_screen": ("retain90", retain_screen),
    }
    return {
        "seed": seed,
        "dataset": DATASET,
        "qa_per_author": QA_PER_AUTHOR,
        "parts": {k: {"config": cfg, "authors": sorted(auth), "rows": _rows(auth)} for k, (cfg, auth) in parts.items()},
    }


def check_split(split):
    p = split["parts"]
    assert not set(p["forget_A"]["authors"]) & set(p["forget_B"]["authors"]), "A and B overlap"
    assert set(p["forget_A_dir"]["authors"]) | set(p["forget_A_dev"]["authors"]) == set(p["forget_A"]["authors"])
    assert not set(p["forget_A_dir"]["authors"]) & set(p["forget_A_dev"]["authors"]), "A_dir and A_dev overlap"
    retain_sets = [set(p[k]["authors"]) for k in ("retain_dir", "retain_eval", "retain_screen")]
    assert sum(map(len, retain_sets)) == len(set.union(*retain_sets)), "retain parts overlap"
    assert len(p["forget_B"]["rows"]) == 200 and len(p["forget_A"]["rows"]) == 200


def get_split(root=None, seed=SEED):
    """Load data/split.json, or create it (deterministically) if it doesn't exist."""
    path = project_root(root) / "data" / "split.json"
    if path.exists():
        split = json.loads(path.read_text())
        if split["seed"] != seed:
            raise ValueError(f"{path} was made with seed {split['seed']}, not {seed}. Delete it to regenerate.")
    else:
        split = make_split(seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(split, indent=1))
        print(f"wrote {path}")
    check_split(split)
    return split


def load_qa(part, root=None, limit=None):
    """Questions and answers for a split part (forget_B, retain_eval, ...) or a whole TOFU config
    (real_authors, world_facts, ...). Returns {"question": [...], "answer": [...]}."""
    from datasets import load_dataset

    split = get_split(root)
    if part in split["parts"]:
        info = split["parts"][part]
        ds = load_dataset(DATASET, info["config"], split="train").select(info["rows"])
    else:
        ds = load_dataset(DATASET, part, split="train")
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    return {"question": list(ds["question"]), "answer": list(ds["answer"])}


def load_perturbed(part, root=None, limit=None):
    """For a forget10 part (forget_B, forget_A, ...): question, answer, paraphrased_answer and the 5
    perturbed_answer strings from TOFU's forget10_perturbed config (row-aligned with forget10; checked)."""
    from datasets import load_dataset

    split = get_split(root)
    info = split["parts"].get(part)
    if not info or info["config"] != "forget10":
        raise ValueError(f"perturbed answers are only available for forget10 parts, not '{part}'")
    base = load_dataset(DATASET, "forget10", split="train").select(info["rows"])
    pert = load_dataset(DATASET, "forget10_perturbed", split="train").select(info["rows"])
    if list(base["question"]) != list(pert["question"]):
        raise ValueError("forget10 and forget10_perturbed rows are not aligned")
    if limit:
        pert = pert.select(range(min(limit, len(pert))))
    return {k: list(pert[k]) for k in ("question", "answer", "paraphrased_answer", "perturbed_answer")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    split = get_split(args.root, args.seed)
    print(f"seed={split['seed']}")
    for name, info in split["parts"].items():
        print(f"  {name:13s} {info['config']:9s} {len(info['authors']):2d} authors {len(info['rows']):3d} QA  authors={info['authors']}")


if __name__ == "__main__":
    main()
