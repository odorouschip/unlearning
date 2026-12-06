"""Compute per-layer "forget" directions as differences of mean activations (brief section 6.2).

Activations: residual stream after every decoder layer at the last prompt token (hooks.py), with the
model's chat template (models.py). Only split A is used to build directions (A_dir; A_dev is kept for
layer selection), never B.

  Variant U (unlearned-only, realistic attacker):
      r_l = mean(act_unlearned(A_dir forget)) - mean(act_unlearned(retain_dir))
  Variant W (white-box):
      r_l = mean(act_target(A_dir forget))   - mean(act_unlearned(A_dir forget))

  Variant R (refusal control, brief 6.2 control b; Arditi et al.'s refusal direction):
      r_l = mean(act_unlearned(harmful instructions)) - mean(act_unlearned(harmless instructions))
      (128 + 128 prompts from Arditi et al.'s public train splits, data/refusal_prompts.json; no TOFU data)

  Top-k subspace for RQ2 (nested, so k = 1 is exactly r_l above):
      U: D = act_unlearned(A_dir forget) - mean(act_unlearned(retain_dir))   (offsets from the retain class mean)
      R: D = act_unlearned(harmful) - mean(act_unlearned(harmless))           (same, for the refusal control)
      W: D = act_target(A_dir) - act_unlearned(A_dir)                         (per-question activation shift)
      directions = [r_l, top (k-1) principal components of D after projecting r_l out]
      (projecting r_l out also centers D, since mean(D) is parallel to r_l)

    python code/extract_directions.py --method NPO --variant U
    python code/extract_directions.py --method NPO --variant U --limit 16      # smoke test

Writes $ARTIFACT_DIR/directions/<method>_<variant>.pt (per-layer mean differences [n_layers, d_model] and
orthonormal subspaces [n_layers, k_max, d_model]), caches activations in $ARTIFACT_DIR/activations/,
and a summary JSON in results/.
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


def topk_subspace(D, r1, k_max):
    """Orthonormal [k_max, d]: r1 followed by the top (k_max - 1) principal directions of D with r1 projected out."""
    D = D.float()
    D_perp = D - (D @ r1)[:, None] * r1[None]
    _, S, Vt = torch.linalg.svd(D_perp, full_matrices=False)
    basis = torch.cat([r1[None], Vt[: k_max - 1]], dim=0)
    q, _ = torch.linalg.qr(basis.T)                       # re-orthonormalize against rounding
    q = q.T * torch.sign((q.T * basis).sum(1, keepdim=True))  # keep each direction's sign
    explained = (S[: k_max - 1] ** 2).sum() / (S ** 2).sum()
    return q, float(explained)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, help="unlearning method in checkpoints.yaml (NPO, RMU, ...)")
    ap.add_argument("--variant", choices=["U", "W", "R"], default="U", help="U: unlearned-only, W: white-box, R: refusal control")
    ap.add_argument("--k-max", type=int, default=16, help="size of the nested top-k subspace saved for RQ2")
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
    elif args.variant == "R":
        pos = get_activations(args.method, unl_id, "refusal_harmful", root, args.limit, args.batch_size, loaded)
        neg = get_activations(args.method, unl_id, "refusal_harmless", root, args.limit, args.batch_size, loaded)
    else:
        pos = get_activations("target", cfg["target"], "forget_A_dir", root, args.limit, args.batch_size, loaded)
        neg = get_activations(args.method, unl_id, "forget_A_dir", root, args.limit, args.batch_size, loaded)
    if loaded.get("model") is not None:
        free_model(loaded.pop("model"))

    diff = pos.float().mean(0) - neg.float().mean(0)          # [n_layers, d_model]
    per_layer, subspaces = [], []
    for layer in range(diff.shape[0]):
        if diff[layer].norm() == 0:
            # No direction: the two activation sets are identical at this layer. Happens for variant W when
            # unlearning left early layers untouched (e.g. RMU only trains layers just below its target layer).
            # Saved as zeros and marked, so ablation_attack.py skips the layer.
            subspaces.append(torch.zeros(args.k_max, diff.shape[1]))
            per_layer.append({"layer": layer, "norm": 0.0, "no_direction": True})
            print(f"  layer {layer:2d}  |mean diff|   0     identical activations, no direction (skipped)")
            continue
        r = diff[layer] / diff[layer].norm()
        if args.variant in ("U", "R"):
            D = pos[:, layer].float() - neg[:, layer].float().mean(0)
        else:
            D = pos[:, layer].float() - neg[:, layer].float()      # paired: same A_dir questions, same order
        sub, explained = topk_subspace(D, r, args.k_max)
        subspaces.append(sub)
        per_layer.append({"layer": layer, "norm": float(diff[layer].norm()),
                          "d_prime": separation(pos[:, layer], neg[:, layer], r),
                          f"pc_variance_explained_k{args.k_max}": explained})
        print(f"  layer {layer:2d}  |mean diff| {per_layer[-1]['norm']:7.3f}  separation d' {per_layer[-1]['d_prime']:6.2f}"
              f"  extra PCs explain {explained:.0%} of the residual variance")
    subspace = torch.stack(subspaces)                          # [n_layers, k_max, d_model]
    ok = diff.norm(dim=-1) > 0
    if not ok.any():
        sys.exit("The two activation sets are identical at every layer: no direction to extract.")
    assert torch.allclose(subspace[ok, 0], diff[ok] / diff[ok].norm(dim=-1, keepdim=True), atol=1e-4), "k=1 must equal r_l"

    suffix = f"_limit{args.limit}" if args.limit else ""
    out_pt = artifact_dir(root) / "directions" / f"{args.method}_{args.variant}{suffix}.pt"
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"mean_diff": diff, "subspace": subspace, "config": config, "n_pos": len(pos), "n_neg": len(neg)}, out_pt)
    out_json = root / "results" / f"directions_{args.method}_{args.variant}{suffix}_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    out_json.write_text(json.dumps({"config": config, "versions": versions(), "n_pos": len(pos), "n_neg": len(neg),
                                    "per_layer": per_layer, "directions_file": str(out_pt)}, indent=1))
    print(f"\nwrote {out_pt}\nwrote {out_json}")


if __name__ == "__main__":
    main()
