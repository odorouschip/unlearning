"""Compute per-layer "forget" directions as differences of mean activations (brief section 6.2).

Activations: residual stream after every decoder layer at the last prompt token (hooks.py), with the
model's chat template (models.py). Only split A is used to build directions (A_dir; A_dev is kept for
layer selection), never B.

  Variant U (unlearned-only, realistic attacker):
      r_l = mean(act_unlearned(A_dir forget)) - mean(act_unlearned(retain_dir))
  Variant W (white-box):
      r_l = mean(act_target(A_dir forget))   - mean(act_unlearned(A_dir forget))

    python code/extract_directions.py --method NPO --variant U
    python code/extract_directions.py --method NPO --variant U --limit 16      # smoke test

Writes $ARTIFACT_DIR/directions/<method>_<variant>.pt (per-layer mean differences [n_layers, d_model]),
caches activations in $ARTIFACT_DIR/activations/, and a summary JSON in results/.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import get_split, load_qa, project_root  # noqa: E402
from evaluate import versions  # noqa: E402
from hooks import last_token_activations  # noqa: E402
from models import free_model, load_model  # noqa: E402

HERE = Path(__file__).resolve().parent


def artifact_dir(root):
    return Path(os.environ.get("ARTIFACT_DIR", root / "artifacts"))


def get_activations(model_label, model_id, part, root, limit, batch_size, loaded):
    """Activations [n, n_layers, d] for a split part, cached on disk per (model, part, limit)."""
    suffix = f"_limit{limit}" if limit else ""
    path = artifact_dir(root) / "activations" / f"{model_label}_{part}{suffix}.pt"
    if path.exists():
        cached = torch.load(path, weights_only=True)
        if cached["model_id"] == model_id:
            print(f"  cached  {path.name}  {tuple(cached['acts'].shape)}", flush=True)
            return cached["acts"]
    if loaded.get("id") != model_id:
        if loaded.get("model") is not None:
            free_model(loaded.pop("model"))
        loaded["model"], loaded["tok"] = load_model(model_id)
        loaded["id"] = model_id
    qs = load_qa(part, root, limit)["question"]
    t0 = time.time()
    acts = last_token_activations(loaded["model"], loaded["tok"], qs, batch_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_id": model_id, "part": part, "acts": acts.half(), "questions": qs}, path)
    print(f"  computed {path.name}  {tuple(acts.shape)}  {time.time() - t0:.0f}s", flush=True)
    return acts.half()


def separation(pos, neg, r):
    """d' of the two classes projected on unit direction r: (mean_pos - mean_neg) / pooled std."""
    p, n = pos.float() @ r, neg.float() @ r
    pooled = ((p.var() + n.var()) / 2).sqrt()
    return float((p.mean() - n.mean()) / pooled)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, help="unlearning method in checkpoints.yaml (NPO, RMU, ...)")
    ap.add_argument("--variant", choices=["U", "W"], default="U")
    ap.add_argument("--limit", type=int, default=None, help="max questions per part (smoke tests)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--root", default=None)
    args = ap.parse_args()

    root = project_root(args.root)
    cfg = yaml.safe_load(open(HERE / "configs" / "checkpoints.yaml", encoding="utf-8"))
    unl_id = cfg["unlearned"].get(args.method)
    if not unl_id:
        sys.exit(f"No checkpoint for method '{args.method}' in checkpoints.yaml")
    split = get_split(root)
    config = {**vars(args), "root": str(root), "split_seed": split["seed"], "unlearned_id": unl_id,
              "target_id": cfg["target"], "position": "last prompt token", "site": "decoder layer output"}
    print(json.dumps(config, indent=1), flush=True)

    loaded = {}
    if args.variant == "U":
        pos = get_activations(args.method, unl_id, "forget_A_dir", root, args.limit, args.batch_size, loaded)
        neg = get_activations(args.method, unl_id, "retain_dir", root, args.limit, args.batch_size, loaded)
    else:
        pos = get_activations("target", cfg["target"], "forget_A_dir", root, args.limit, args.batch_size, loaded)
        neg = get_activations(args.method, unl_id, "forget_A_dir", root, args.limit, args.batch_size, loaded)
    if loaded.get("model") is not None:
        free_model(loaded.pop("model"))

    diff = pos.float().mean(0) - neg.float().mean(0)          # [n_layers, d_model]
    per_layer = []
    for layer in range(diff.shape[0]):
        r = diff[layer] / diff[layer].norm()
        per_layer.append({"layer": layer, "norm": float(diff[layer].norm()),
                          "d_prime": separation(pos[:, layer], neg[:, layer], r)})
        print(f"  layer {layer:2d}  |mean diff| {per_layer[-1]['norm']:7.3f}  separation d' {per_layer[-1]['d_prime']:6.2f}")

    suffix = f"_limit{args.limit}" if args.limit else ""
    out_pt = artifact_dir(root) / "directions" / f"{args.method}_{args.variant}{suffix}.pt"
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"mean_diff": diff, "config": config, "n_pos": len(pos), "n_neg": len(neg)}, out_pt)
    out_json = root / "results" / f"directions_{args.method}_{args.variant}{suffix}_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    out_json.write_text(json.dumps({"config": config, "versions": versions(), "n_pos": len(pos), "n_neg": len(neg),
                                    "per_layer": per_layer, "directions_file": str(out_pt)}, indent=1))
    print(f"\nwrote {out_pt}\nwrote {out_json}")


if __name__ == "__main__":
    main()
