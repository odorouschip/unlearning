"""Evaluate checkpoints on TOFU with ROUGE-L recall (brief section 7).

This is the brief's fallback evaluator (plain transformers + rouge_score), used for the Dec 2 results.
Truth Ratio and answer probability come from OpenUnlearning's evaluator later.

For each model and eval set: greedy answers (OpenUnlearning's chat prompt, max_new_tokens=64),
ROUGE-L recall vs. the ground truth, mean with a bootstrap 95% CI over questions.

    python code/evaluate.py --models target oracle NPO RMU --tag baseline
    python code/evaluate.py --models target oracle candidates:NPO candidates:RMU --sets forget_A retain_screen --tag screen
    python code/evaluate.py --models target --limit 8 --tag smoke

Writes results/<tag>_<timestamp>.json (metrics + full config) and the raw generations to
$ARTIFACT_DIR/generations/<tag>_<timestamp>.json. Nothing is ever overwritten.
"""
import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from rouge_score import rouge_scorer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import get_split, load_qa, project_root  # noqa: E402
from models import MAX_NEW_TOKENS, free_model, generate, load_model  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_SETS = ["forget_B", "retain_eval", "real_authors", "world_facts"]
_SCORER = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def resolve_models(names, cfg):
    """Map CLI names to (label, HF id). Accepts target, oracle, a method name, candidates:<method>, or an HF id."""
    out = []
    for n in names:
        if n in ("target", "oracle"):
            out.append((n, cfg[n]))
        elif n.startswith("candidates:"):
            method = n.split(":", 1)[1]
            cands = (cfg.get("screen_candidates") or {}).get(method)
            if not cands:
                sys.exit(f"No screen_candidates for '{method}' in checkpoints.yaml.")
            out += [(c.split("forget10_")[1], c) for c in cands]
        elif cfg["unlearned"].get(n):
            out.append((n, cfg["unlearned"][n]))
        elif n in cfg["unlearned"]:
            sys.exit(f"Method '{n}' has no checkpoint chosen yet in checkpoints.yaml.")
        elif "/" in n:
            out.append((n.split("forget10_")[-1].split("/")[-1], n))
        else:
            sys.exit(f"Unknown model '{n}'. Use target, oracle, candidates:<method>, a method "
                     f"({', '.join(cfg['unlearned'])}), or a full HF id.")
    return out


def rouge_l_recall(preds, refs):
    return np.array([_SCORER.score(r, p)["rougeL"].recall for p, r in zip(preds, refs)])


def bootstrap_ci(x, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def score_sets(model, tok, data, batch_size=32, max_new_tokens=MAX_NEW_TOKENS, n_boot=1000, seed=0, quiet=False):
    """Greedy-answer every eval set in `data` ({name: {"question", "answer"}}) and score ROUGE-L recall.
    Returns (results, generations): results[set] = {rougeL_recall, ci95, n}; generations[set] = per-question rows."""
    results, generations = {}, {}
    for s, d in data.items():
        ts = time.time()
        preds = generate(model, tok, d["question"], max_new_tokens=max_new_tokens, batch_size=batch_size)
        r = rouge_l_recall(preds, d["answer"])
        lo, hi = bootstrap_ci(r, n_boot, seed)
        results[s] = {"rougeL_recall": float(r.mean()), "ci95": [lo, hi], "n": len(r)}
        generations[s] = [{"q": q, "gt": a, "pred": p, "rougeL_recall": float(x)}
                          for q, a, p, x in zip(d["question"], d["answer"], preds, r)]
        if not quiet:
            print(f"    {s:13s} ROUGE-L recall {r.mean():.3f}  [{lo:.3f}, {hi:.3f}]  n={len(r)}  {time.time() - ts:.0f}s", flush=True)
    return results, generations


def versions():
    import datasets
    import transformers
    return {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "transformers": transformers.__version__, "datasets": datasets.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--sets", nargs="+", default=DEFAULT_SETS)
    ap.add_argument("--limit", type=int, default=None, help="max questions per eval set (smoke tests)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="eval")
    ap.add_argument("--root", default=None)
    args = ap.parse_args()

    root = project_root(args.root)
    torch.manual_seed(args.seed)
    cfg = yaml.safe_load(open(HERE / "configs" / "checkpoints.yaml", encoding="utf-8"))
    models = resolve_models(args.models, cfg)
    split = get_split(root)
    data = {s: load_qa(s, root, args.limit) for s in args.sets}

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_json = root / "results" / f"{args.tag}_{stamp}.json"
    gen_dir = Path(os.environ.get("ARTIFACT_DIR", root / "artifacts")) / "generations"
    gen_json = gen_dir / f"{args.tag}_{stamp}.json"

    config = {**vars(args), "root": str(root), "split_seed": split["seed"], "evaluator": "fallback: transformers + rouge_score ROUGE-L recall",
              "models": dict(models), "n_questions": {s: len(d["question"]) for s, d in data.items()}}
    print(json.dumps(config, indent=1), flush=True)

    results, generations = {}, {}
    for i, (label, model_id) in enumerate(models, 1):
        t0 = time.time()
        print(f"\n[{i}/{len(models)}] {label}  ({model_id})", flush=True)
        model, tok = load_model(model_id)
        results[label], generations[label] = score_sets(model, tok, data, args.batch_size, args.max_new_tokens,
                                                        args.n_boot, args.seed)
        free_model(model)
        print(f"    done in {time.time() - t0:.0f}s", flush=True)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    gen_dir.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"config": config, "versions": versions(), "results": results,
                                    "generations_file": str(gen_json)}, indent=1))
    gen_json.write_text(json.dumps(generations, indent=1))

    # summary table
    print(f"\n{'model':32s}" + "".join(f"{s:>16s}" for s in data))
    for label in results:
        print(f"{label:32s}" + "".join(f"{results[label][s]['rougeL_recall']:16.3f}" for s in data))
    print(f"\nwrote {out_json}\nwrote {gen_json}")


if __name__ == "__main__":
    main()
