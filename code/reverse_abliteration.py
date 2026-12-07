"""Stretch goal (brief section 6.6): reverse abliteration used as an unlearning method.

Abliteration (Arditi et al.) removes one direction from a model's weights. Here we remove the "forget-set"
direction from the TARGET model (which knows the forget set) and treat the result as one more unlearned model,
"RevAbl", which then faces the same evaluation and attacks as the six OpenUnlearning methods.

1. Direction, per layer l, on the target model (last prompt token, as in extract_directions.py):
       r_l = mean(act(forget10: A + B)) - mean(act(retain_dir))
   The whole forget set (A + B) is used because this is now the unlearning method, and an unlearning method
   gets the full forget set; retain_dir is the same retain slice the attack directions use.
2. Layer: chosen on non-B data with the checkpoint-screen rule (select_checkpoints.py), with the direction
   applied by hook ablation (equal to weight orthogonalization; test_hooks.py):
       passes = retain_screen ROUGE >= 0.9 x target's  AND  forget_A_dev closes >= 50% of the target-oracle gap
       pick the lowest forget_A_dev ROUGE among passing layers;
       fallback if none passes both: the best retain_screen among layers passing the forget bar;
       if none passes the forget bar either: the lowest forget_A_dev among layers passing the utility bar.
3. Orthogonalize the target's weights against r_l (embedding, every o_proj and down_proj; the tied output head
   is untied and left unchanged) and save the model to $ARTIFACT_DIR/models/RevAbl.
4. Check: reload it from disk and compare its greedy answers with the hook version on forget_A_dev.

    python code/reverse_abliteration.py --limit 8          # smoke test (saves to models/RevAbl_limit8)
    python code/reverse_abliteration.py                    # ~15 min on an RTX 5070

Then RevAbl is used like any method in checkpoints.yaml (unlearned: RevAbl: $ARTIFACT_DIR/models/RevAbl):
    python code/evaluate.py --models RevAbl --tag revabl_baseline                  # forget_B + utility
    python code/evaluate.py --models RevAbl --sets forget_B --metrics prob --tag revabl_baseline_prob
    bash code/run_rq1.sh U RevAbl; bash code/run_rq1.sh W RevAbl                   # ablation attack
    bash code/run_rq3.sh 0 RevAbl; bash code/run_rq3.sh 1 RevAbl; bash code/run_rq3.sh 2 RevAbl   # relearning

Writes results/revabl_selection_<timestamp>.json (per-layer scores, chosen layer, checks, config).
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from data import get_split, load_qa, project_root  # noqa: E402
from evaluate import score_sets, versions  # noqa: E402
from extract_directions import artifact_dir, get_activations  # noqa: E402
from hooks import ablate, orthogonalize_weights, orthonormalize  # noqa: E402
from models import free_model, generate, load_model  # noqa: E402

UTILITY_FRAC = 0.9     # same bars as select_checkpoints.py
MIN_GAP_CLOSED = 0.5


def choose_layer(rows, target, oracle):
    """rows: [{layer, forget_A_dev, retain_screen}]. Returns (layer, rule that picked it)."""
    util_bar = UTILITY_FRAC * target["retain_screen"]
    forget_bar = target["forget_A_dev"] - MIN_GAP_CLOSED * (target["forget_A_dev"] - oracle["forget_A_dev"])
    for r in rows:
        r["passes_utility"] = r["retain_screen"] >= util_bar
        r["passes_forget"] = r["forget_A_dev"] <= forget_bar
    both = [r for r in rows if r["passes_utility"] and r["passes_forget"]]
    if both:
        return min(both, key=lambda r: r["forget_A_dev"])["layer"], "passes both bars: lowest forget_A_dev"
    forget_ok = [r for r in rows if r["passes_forget"]]
    if forget_ok:
        return max(forget_ok, key=lambda r: r["retain_screen"])["layer"], \
            "fallback (no layer passes both): best retain_screen among layers passing the forget bar"
    util_ok = [r for r in rows if r["passes_utility"]] or rows
    return min(util_ok, key=lambda r: r["forget_A_dev"])["layer"], \
        "fallback (no layer passes the forget bar): lowest forget_A_dev among layers passing the utility bar"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layer", type=int, default=None, help="skip selection and use this layer")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: N questions per set")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out-name", default="RevAbl", help="model folder under $ARTIFACT_DIR/models/")
    ap.add_argument("--root", default=None)
    args = ap.parse_args()

    root = project_root(args.root)
    cfg = yaml.safe_load(open(HERE / "configs" / "checkpoints.yaml", encoding="utf-8"))
    split = get_split(root)
    out_name = args.out_name + (f"_limit{args.limit}" if args.limit else "")
    out_dir = artifact_dir(root) / "models" / out_name
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    config = {**vars(args), "root": str(root), "split_seed": split["seed"], "target_id": cfg["target"],
              "oracle_id": cfg["oracle"], "direction": "mean(target, forget_A + forget_B) - mean(target, retain_dir)",
              "selection_sets": ["forget_A_dev", "retain_screen"], "utility_frac": UTILITY_FRAC,
              "min_gap_closed": MIN_GAP_CLOSED, "model_dir": str(out_dir)}
    print(json.dumps(config, indent=1), flush=True)
    sel_data = {s: load_qa(s, root, args.limit) for s in ("forget_A_dev", "retain_screen")}

    # --- 1. direction per layer, on the target ---
    loaded = {}
    acts = {p: get_activations("target", cfg["target"], p, root, args.limit, args.batch_size, loaded)
            for p in ("forget_A", "forget_B", "retain_dir")}
    if loaded.get("model") is not None:
        free_model(loaded.pop("model"))
    forget = torch.cat([acts["forget_A"], acts["forget_B"]]).float()
    diff = forget.mean(0) - acts["retain_dir"].float().mean(0)           # [n_layers, d]
    n_layers = diff.shape[0]
    print(f"direction norms per layer: {[round(x, 1) for x in diff.norm(dim=-1).tolist()]}", flush=True)

    # --- 2. layer selection (non-B data only) ---
    t0 = time.time()
    model, tok = load_model(cfg["oracle"])
    oracle, _ = score_sets(model, tok, {"forget_A_dev": sel_data["forget_A_dev"]}, args.batch_size, quiet=True)
    free_model(model)
    model, tok = load_model(cfg["target"])
    target, _ = score_sets(model, tok, sel_data, args.batch_size, quiet=True)
    ref = {"target": {s: target[s]["rougeL_recall"] for s in sel_data},
           "oracle": {"forget_A_dev": oracle["forget_A_dev"]["rougeL_recall"]}}
    print(f"\ntarget: forget_A_dev {ref['target']['forget_A_dev']:.3f}  retain_screen {ref['target']['retain_screen']:.3f};"
          f"  oracle: forget_A_dev {ref['oracle']['forget_A_dev']:.3f}", flush=True)
    rows = []
    layers = range(n_layers) if args.layer is None else [args.layer]
    for layer in layers:
        with ablate(model, diff[layer]):
            r, _ = score_sets(model, tok, sel_data, args.batch_size, quiet=True)
        rows.append({"layer": layer, **{s: r[s]["rougeL_recall"] for s in sel_data}})
        print(f"  layer {layer:2d}  forget_A_dev {rows[-1]['forget_A_dev']:.3f}  "
              f"retain_screen {rows[-1]['retain_screen']:.3f}", flush=True)
    if args.layer is None:
        layer, rule = choose_layer(rows, ref["target"], ref["oracle"])
    else:
        layer, rule = args.layer, "given by --layer"
    print(f"  -> layer {layer}: {rule}  ({time.time() - t0:.0f}s)", flush=True)

    # --- 3. weight orthogonalization, save ---
    R = orthonormalize(diff[layer])
    check_qs = sel_data["forget_A_dev"]["question"][:16]
    with ablate(model, R):
        hook_ans = generate(model, tok, check_qs, batch_size=args.batch_size)
    head_before = model.lm_head.weight.detach().clone()
    orthogonalize_weights(model, R)
    model.config.tie_word_embeddings = False   # keep the untied, unchanged output head when reloading
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    torch.save({"layer": layer, "direction": R.cpu(), "config": config}, out_dir / "revabl_direction.pt")
    free_model(model)
    print(f"saved {out_dir}", flush=True)

    # --- 4. reload from disk and check ---
    model, tok = load_model(str(out_dir))
    untied = model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr()
    head_same = torch.equal(model.lm_head.weight.detach(), head_before.to(model.device))
    residual = (model.model.embed_tokens.weight.float() @ R.to(model.device).T).abs().max().item()
    disk_ans = generate(model, tok, check_qs, batch_size=args.batch_size)
    same = sum(a == b for a, b in zip(hook_ans, disk_ans))
    free_model(model)
    checks = {"lm_head_untied": untied, "lm_head_unchanged": head_same, "embedding_max_abs_along_r": residual,
              "identical_answers_hook_vs_saved": f"{same}/{len(check_qs)}"}
    print(f"checks: {checks}", flush=True)
    for a, b in zip(hook_ans, disk_ans):
        if a != b:
            print(f"  hook:  {a!r}\n  saved: {b!r}")
    if not (untied and head_same and residual < 1e-2 and same >= 0.8 * len(check_qs)):
        sys.exit("saved model does not match the hook version; see checks above")

    out = root / "results" / f"revabl_selection{'_limit' + str(args.limit) if args.limit else ''}_{stamp}.json"
    out.write_text(json.dumps({"config": config, "versions": versions(), "reference": ref, "layer_selection": rows,
                               "selected_layer": layer, "rule": rule, "checks": checks,
                               "direction_norms": diff.norm(dim=-1).tolist()}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
