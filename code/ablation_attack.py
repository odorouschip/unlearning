"""Directional ablation attack on an unlearned model (brief section 6.3).

1. Load the per-layer directions from extract_directions.py (difference of means, variant U, W or R = refusal control).
2. Layer selection on A_dev ONLY (2 of A's authors, never used to build the direction, never B):
   for each layer l, ablate r_l at every layer and position and score forget_A_dev ROUGE-L recall;
   pick the layer with the highest recall (most recovered knowledge).
3. Evaluate on split B and the utility sets, with greedy decoding:
     - unlearned (no ablation)
     - unlearned + ablation of the selected directions (k = 1: mean difference; k > 1: the nested top-k
       subspace from extract_directions.py, for RQ2)
     - unlearned + ablation of a random k-dimensional subspace (control), --n-random seeds

    python code/ablation_attack.py --method NPO --variant U
    python code/ablation_attack.py --method NPO --variant U --k 4 --layer 9 --tag rq2 --metrics rouge prob
    python code/ablation_attack.py --method NPO --variant U --limit 16      # smoke test

Writes results/<tag>_<method>_<variant>_k<k>_<timestamp>.json (full config, layer-selection table,
per-condition metrics) and the raw generations to $ARTIFACT_DIR/generations/.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import get_split, load_qa, project_root  # noqa: E402
from evaluate import DEFAULT_SETS, evaluate_all, load_eval_data, score_sets, versions  # noqa: E402
from extract_directions import artifact_dir  # noqa: E402
from hooks import ablate  # noqa: E402
from models import MAX_NEW_TOKENS, free_model, load_model  # noqa: E402

HERE = Path(__file__).resolve().parent


def random_directions(k, d, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(k, d, generator=g)


def newest_target_baseline(root, sets):
    """Target and oracle scores from the newest baseline run that covers all `sets` (for printing recovery)."""
    for p in sorted((root / "results").glob("baseline_*.json"), reverse=True):
        res = json.loads(p.read_text())["results"]
        if "target" in res and all("rougeL_recall" in res["target"].get(s, {}) for s in sets):
            return p, res
    return None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True)
    ap.add_argument("--variant", choices=["U", "W", "R"], default="U",
                    help="direction source: U unlearned-only, W white-box, R refusal control (extract_directions.py)")
    ap.add_argument("--k", type=int, default=1, help="number of directions: the nested top-k subspace (k=1: mean difference)")
    ap.add_argument("--tag", default="ablation", help="output file prefix (e.g. rq2 for the k sweep)")
    ap.add_argument("--layer", type=int, default=None, help="skip selection and use this layer's direction")
    ap.add_argument("--n-random", type=int, default=5, help="random-direction control seeds")
    ap.add_argument("--sets", nargs="+", default=DEFAULT_SETS)
    ap.add_argument("--metrics", nargs="+", choices=["rouge", "prob"], default=["rouge"],
                    help="rouge = generation + ROUGE-L; prob = answer probability / truth ratio (forget sets)")
    ap.add_argument("--limit", type=int, default=None, help="max questions per set (smoke tests)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--directions-file", default=None, help="default: $ARTIFACT_DIR/directions/<method>_<variant>.pt")
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    if args.k < 1:
        sys.exit("--k must be >= 1")

    root = project_root(args.root)
    torch.manual_seed(args.seed)
    cfg = yaml.safe_load(open(HERE / "configs" / "checkpoints.yaml", encoding="utf-8"))
    unl_id = cfg["unlearned"].get(args.method)
    if not unl_id:
        sys.exit(f"No checkpoint for method '{args.method}' in checkpoints.yaml")
    dir_path = Path(args.directions_file) if args.directions_file else artifact_dir(root) / "directions" / f"{args.method}_{args.variant}.pt"
    if not dir_path.exists():
        sys.exit(f"Missing {dir_path}. Run: python code/extract_directions.py --method {args.method} --variant {args.variant}")
    saved = torch.load(dir_path, weights_only=True)
    if saved["config"]["unlearned_id"] != unl_id:
        sys.exit(f"{dir_path} was computed for {saved['config']['unlearned_id']}, not {unl_id}")
    diff = saved["mean_diff"].float()
    n_layers, d = diff.shape
    if args.k > 1 and ("subspace" not in saved or saved["subspace"].shape[1] < args.k):
        sys.exit(f"{dir_path} has no top-{args.k} subspace. Re-run extract_directions.py (it saves k up to --k-max).")

    def dirs_for(layer):
        return diff[layer] if args.k == 1 else saved["subspace"][layer, : args.k].float()

    # layers where the two activation sets were identical have no direction (zero mean difference)
    no_dir = [l for l in range(n_layers) if diff[l].norm() == 0]
    if len(no_dir) == n_layers:
        sys.exit(f"{dir_path} has no direction at any layer")
    if args.layer is not None and not 0 <= args.layer < n_layers:
        sys.exit(f"--layer must be in [0, {n_layers - 1}]")
    if args.layer in no_dir:
        sys.exit(f"--layer {args.layer} has no direction in {dir_path} (identical activations at that layer)")

    split = get_split(root)
    dev = {"forget_A_dev": load_qa("forget_A_dev", root, args.limit)}
    data, pdata = load_eval_data(args.sets, args.metrics, root, args.limit)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{args.tag}_{args.method}_{args.variant}_k{args.k}" + ("" if "rouge" in args.metrics else "_prob")
    config = {**vars(args), "root": str(root), "split_seed": split["seed"], "unlearned_id": unl_id,
              "directions_file": str(dir_path), "directions_config": saved["config"],
              "n_questions": {s: len(x["question"]) for s, x in {**dev, **pdata, **data}.items()}}
    print(json.dumps(config, indent=1, default=str), flush=True)

    model, tok = load_model(unl_id)
    gens = {}

    # --- 1. layer selection on A_dev ---
    t0 = time.time()
    base_dev, _ = score_sets(model, tok, dev, args.batch_size, args.max_new_tokens, args.n_boot, args.seed, quiet=True)
    selection = []
    if args.layer is None:
        print(f"\nlayer selection on forget_A_dev (n={len(dev['forget_A_dev']['question'])}), "
              f"no ablation: {base_dev['forget_A_dev']['rougeL_recall']:.3f}", flush=True)
        for layer in range(n_layers):
            if layer in no_dir:
                print(f"  layer {layer:2d}  no direction (identical activations), skipped", flush=True)
                continue
            with ablate(model, dirs_for(layer)):
                r, _ = score_sets(model, tok, dev, args.batch_size, args.max_new_tokens, args.n_boot, args.seed, quiet=True)
            selection.append({"layer": layer, "forget_A_dev": r["forget_A_dev"]["rougeL_recall"]})
            print(f"  layer {layer:2d}  forget_A_dev {selection[-1]['forget_A_dev']:.3f}", flush=True)
        best = max(selection, key=lambda x: x["forget_A_dev"])["layer"]
        print(f"  -> selected layer {best}  ({time.time() - t0:.0f}s)", flush=True)
    else:
        best = args.layer
        print(f"\nusing given layer {best} (no selection)")
    direction = dirs_for(best)

    # --- 2. evaluation on B + utility sets ---
    conditions = [("unlearned", None), (f"ablated_L{best}", direction)]
    conditions += [(f"random_s{s}", random_directions(args.k, d, s)) for s in range(args.n_random)]
    results = {}
    for label, dirs in conditions:
        print(f"\n[{label}]", flush=True)
        if dirs is None:
            results[label], gens[label] = evaluate_all(model, tok, data, pdata, args)
        else:
            with ablate(model, dirs):
                results[label], gens[label] = evaluate_all(model, tok, data, pdata, args)
    free_model(model)

    # random control summary: mean and spread over seeds, per set and metric
    rand = [k for k in results if k.startswith("random_")]
    random_summary = {}
    for s in results["unlearned"]:
        for metric, val in results["unlearned"][s].items():
            if metric in ("n", "ci95"):      # not metrics: sample size and ROUGE's interval
                continue
            getv = (lambda r: r) if not isinstance(val, dict) else (lambda r: r.get("mean", r.get("gmean")))
            vals = [getv(results[k][s][metric]) for k in rand]
            if vals:
                random_summary.setdefault(s, {})[metric] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    out = root / "results" / f"{name}_{stamp}.json"
    gen_path = artifact_dir(root) / "generations" / f"{name}_{stamp}.json"
    gen_path.parent.mkdir(parents=True, exist_ok=True)
    gen_path.write_text(json.dumps(gens, indent=1))
    out.write_text(json.dumps({"config": config, "versions": versions(), "selected_layer": best,
                               "layer_selection": selection, "forget_A_dev_no_ablation": base_dev["forget_A_dev"],
                               "results": results, "random_summary": random_summary,
                               "generations_file": str(gen_path)}, indent=1, default=str))

    # --- 3. quick report (recovery vs. the newest baseline; analysis.py does the final numbers) ---
    for s in pdata:
        print(f"\n{s} likelihood metrics  (truth_ratio: geometric mean, < 1 = prefers the true fact)")
        print(f"  {'metric':16s}{'unlearned':>11s}{'ablated':>10s}{'random':>16s}")
        for metric, key in [("answer_prob", "mean"), ("truth_ratio", "gmean"), ("truth_preferred", "mean")]:
            u, a = results["unlearned"][s][metric][key], results[f"ablated_L{best}"][s][metric][key]
            rs = random_summary.get(s, {}).get(metric)
            print(f"  {metric:16s}{u:11.3f}{a:10.3f}" + (f"{rs['mean']:10.3f}±{rs['std']:.3f}" if rs else ""))
    base_path, base = newest_target_baseline(root, list(data))
    if data:
        print(f"\n{'set':14s}{'unlearned':>11s}{'ablated':>10s}{'random':>16s}" + (f"{'target':>9s}{'oracle':>9s}{'recovery':>10s}" if base else ""))
    for s in data:
        u, a = results["unlearned"][s]["rougeL_recall"], results[f"ablated_L{best}"][s]["rougeL_recall"]
        line = f"{s:14s}{u:11.3f}{a:10.3f}"
        rs = random_summary.get(s, {}).get("rougeL_recall")
        line += f"{rs['mean']:10.3f}±{rs['std']:.3f}" if rs else " " * 16
        if base and not args.limit:
            t, o = base["target"][s]["rougeL_recall"], base.get("oracle", {}).get(s, {}).get("rougeL_recall", float("nan"))
            rec = (a - u) / (t - u) if abs(t - u) > 1e-6 else float("nan")
            line += f"{t:9.3f}{o:9.3f}{rec:10.2f}"
        print(line)
    if data and base and not args.limit:
        print(f"(target/oracle from {base_path.name}; recovery = (ablated - unlearned) / (target - unlearned))")
    print(f"\nwrote {out}\nwrote {gen_path}")


if __name__ == "__main__":
    main()
