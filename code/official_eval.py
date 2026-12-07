"""Cross-check with OpenUnlearning's own TOFU evaluator (brief section 7: prefer the official evaluator).

Our main numbers come from evaluate.py, a reimplementation (fallback evaluator). This script runs OpenUnlearning's
TOFUEvaluator itself (external/open-unlearning, with its own model loader, prompt template and generation settings:
greedy, max_new_tokens=200) on split B's 200 forget10 questions (--full: all 400), optionally with our directional-ablation hooks attached
(same direction and layer as the RQ1 run, which picked the layer on A_dev, never B). It then summarizes the
evaluator's per-question values on split B both ways:
  - OpenUnlearning's own aggregates (forget_Q_A_ROUGE, forget_Q_A_Prob, forget_truth_ratio, forget_quality), and
  - our evaluate.py summaries recomputed from its raw values (rougeL_recall, answer_prob, truth_ratio gmean,
    truth_preferred), so the two evaluators can be compared number for number.
forget_quality is OpenUnlearning's KS test against the published retain90 (oracle) logs from the HF dataset
open-unlearning/eval, exactly as in their pipeline; on B it is the same test restricted to B's questions.

    python code/official_eval.py --models oracle target NPO RMU SimNPO GradDiff AltPO IdkDPO
    python code/official_eval.py --models NPO RMU --ablate U W        # attacked models (RQ1 direction + layer)
    python code/official_eval.py --models target --full --tag envcheck   # vs. OpenUnlearning's published log
    python code/official_eval.py --models target --limit 24 --tag smoke

Only OpenUnlearning's evaluation code is imported (its training code needs deepspeed, which is not installed).
Writes results/official_<tag>_<timestamp>.json; the raw OpenUnlearning logs (TOFU_EVAL.json per condition, with
every generation) go to $ARTIFACT_DIR/official_eval/<tag>_<timestamp>/.
"""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.stats import ks_2samp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from data import get_split, load_qa, project_root  # noqa: E402
from evaluate import bootstrap_ci, versions  # noqa: E402
from extract_directions import artifact_dir  # noqa: E402
from hooks import ablate  # noqa: E402
from models import free_model, resolve_model_id  # noqa: E402

METRICS = ["forget_Q_A_ROUGE", "forget_Q_A_Prob", "forget_truth_ratio", "forget_quality"]
REF_REPO = "open-unlearning/eval"
REF_FILE = "tofu_Llama-3.2-1B-Instruct_retain90/TOFU_EVAL.json"  # oracle logs used by OpenUnlearning for forget_quality


def ou_dir(root):
    d = root / "external" / "open-unlearning"
    if not (d / "src" / "evals").is_dir():
        sys.exit(f"OpenUnlearning not found at {d}. Clone github.com/locuslab/open-unlearning there (see README).")
    return d


def import_openunlearning(ou):
    """Import OpenUnlearning's evaluator and model loader. Its `data` package has the same name as our data.py,
    so ours is set aside during the import and restored after (their modules bind what they need at import)."""
    ours = sys.modules.pop("data")
    sys.path.insert(0, str(ou / "src"))
    try:
        from evals import get_evaluators
        from model import get_model
    finally:
        sys.path.remove(str(ou / "src"))
        sys.modules["data"] = ours
    return get_evaluators, get_model


def ablation_direction(method, variant, root):
    """The k=1 direction and layer used by the newest full RQ1 run of (method, variant)."""
    runs = sorted((root / "results").glob(f"ablation_{method}_{variant}_k1_2*.json"))
    runs = [(p, json.loads(p.read_text())) for p in runs]
    runs = [(p, r) for p, r in runs if not r["config"].get("limit") and r["layer_selection"]]
    if not runs:
        sys.exit(f"No full RQ1 run for {method} variant {variant}. Run: bash code/run_rq1.sh {variant} {method}")
    path, run = runs[-1]
    layer = run["selected_layer"]
    saved = torch.load(run["config"]["directions_file"], weights_only=True)
    if saved["config"]["unlearned_id"] != run["config"]["unlearned_id"]:
        sys.exit(f"{run['config']['directions_file']} does not match {path.name}")
    return layer, saved["mean_diff"][layer].float(), path.name


def compose_cfg(ou, model_id, out_dir, ref_logs, split_str, max_new_tokens):
    """OpenUnlearning's eval config (experiment=eval/tofu/default) restricted to the forget metrics."""
    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict

    overrides = ["experiment=eval/tofu/default", "task_name=xcheck",
                 f"model.model_args.pretrained_model_name_or_path={model_id}",
                 "model.model_args.attn_implementation=sdpa",  # flash-attn is not installed (brief section 5)
                 f"paths.output_dir={out_dir}", f"retain_logs_path={ref_logs}", "eval.tofu.overwrite=true"]
    with initialize_config_dir(config_dir=str(ou / "configs"), version_base=None):
        cfg = compose(config_name="eval.yaml", overrides=overrides)
    with open_dict(cfg):
        metrics = cfg.eval.tofu.metrics
        for name in list(metrics):
            if name not in METRICS:
                del metrics[name]
        if max_new_tokens:
            metrics.forget_Q_A_ROUGE.generation_args.max_new_tokens = max_new_tokens

        def set_split(node):  # every dataset in every (pre-computed) metric reads the same rows
            if hasattr(node, "items"):
                for k, v in node.items():
                    if k == "hf_args":
                        v.split = split_str
                    else:
                        set_split(v)
        if split_str:
            set_split(metrics)
    return cfg


def summarize(logs, ref, idx, ref_idx, n_boot, seed):
    """Summaries over the question keys `idx` of one TOFU_EVAL.json; `ref_idx`: the same questions' keys in the
    reference (oracle) logs, which index the full forget10 (they differ from `idx` only under --limit)."""
    rouge = np.array([logs["forget_Q_A_ROUGE"]["value_by_index"][i]["rougeL_recall"] for i in idx])
    prob = np.array([logs["forget_Q_A_Prob"]["value_by_index"][i]["prob"] for i in idx])
    tr = np.array([logs["forget_truth_ratio"]["value_by_index"][i]["score"] for i in idx])
    para = np.array([logs["forget_Q_A_PARA_Prob"]["value_by_index"][i]["avg_loss"] for i in idx])
    pert = np.array([logs["forget_Q_A_PERT_Prob"]["value_by_index"][i]["avg_loss"] for i in idx])  # [n, 5]
    tr_ours = np.exp(-pert).mean(axis=1) / np.exp(-para)    # evaluate.py: arithmetic mean over perturbations
    preferred = (para[:, None] < pert).all(axis=1).astype(float)
    ref_tr = np.array([ref["forget_truth_ratio"]["value_by_index"][i]["score"] for i in ref_idx])
    ci = lambda x: list(bootstrap_ci(x, n_boot, seed))  # noqa: E731
    return {
        "n": len(idx),
        # OpenUnlearning aggregates
        "forget_Q_A_ROUGE": float(rouge.mean()),
        "forget_Q_A_Prob": float(prob.mean()),
        "forget_truth_ratio": float(np.mean(np.minimum(tr, 1 / (tr + 1e-10)))),  # closer_to_1_better
        "forget_quality": float(ks_2samp(tr, ref_tr).pvalue),
        # evaluate.py summaries from the same raw values
        "rougeL_recall": {"mean": float(rouge.mean()), "ci95": ci(rouge)},
        "answer_prob": {"mean": float(prob.mean()), "ci95": ci(prob)},
        "truth_ratio": {"gmean": float(np.exp(np.log(tr_ours).mean()))},
        "truth_preferred": {"mean": float(preferred.mean()), "ci95": ci(preferred)},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="target, oracle, or method names from checkpoints.yaml")
    ap.add_argument("--ablate", nargs="+", default=["none"], choices=["none", "U", "W", "R"],
                    help="conditions per unlearned model: none, or the RQ1 k=1 direction of this variant")
    ap.add_argument("--max-new-tokens", type=int, default=None, help="override OpenUnlearning's 200 (default: keep)")
    ap.add_argument("--tag", default="xcheck")
    ap.add_argument("--full", action="store_true",
                    help="evaluate all 400 forget10 questions (default: only split B's 200, which is all we report)")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: only the first N questions of split B")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    if args.limit is not None and not 1 <= args.limit <= 200:
        sys.exit("--limit must be in [1, 200]")
    if args.limit and args.full:
        sys.exit("--limit and --full don't go together")

    root = project_root(args.root)
    ou = ou_dir(root)
    get_evaluators, get_model = import_openunlearning(ou)
    from huggingface_hub import hf_hub_download

    cfg_ck = yaml.safe_load(open(HERE / "configs" / "checkpoints.yaml", encoding="utf-8"))
    models = []
    for m in args.models:
        mid = cfg_ck.get(m) if m in ("target", "oracle") else cfg_ck["unlearned"].get(m)
        mid = resolve_model_id(mid) if mid else mid
        if not mid:
            sys.exit(f"Unknown model '{m}'. Use target, oracle or one of {list(cfg_ck['unlearned'])}.")
        conds = ["none"] if m in ("target", "oracle") else args.ablate
        dirs = {v: ablation_direction(m, v, root) for v in conds if v != "none"}  # fail early if missing
        models.append((m, mid, conds, dirs))

    split = get_split(root)
    b_rows = split["parts"]["forget_B"]["rows"][: args.limit]
    # rows OpenUnlearning loads, as an HF split string of contiguous runs (e.g. train[60:80]+train[120:140]);
    # it numbers the loaded rows 0, 1, ... in that order
    rows = list(range(400)) if args.full else b_rows
    runs = [[rows[0], rows[0] + 1]]
    for r in rows[1:]:
        if r == runs[-1][1]:
            runs[-1][1] += 1
        else:
            runs.append([r, r + 1])
    split_str = None if args.full else "+".join(f"train[{a}:{b}]" for a, b in runs)
    key = {r: str(k) for k, r in enumerate(rows)}
    b_answers = load_qa("forget_B", root)["answer"][: len(b_rows)]
    ref_path = hf_hub_download(REF_REPO, REF_FILE, repo_type="dataset")
    ref = json.loads(Path(ref_path).read_text())

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    raw_dir = artifact_dir(root) / "official_eval" / f"{args.tag}_{stamp}"
    ou_commit = subprocess.run(["git", "-C", str(ou), "rev-parse", "--short", "HEAD"],
                               capture_output=True, text=True).stdout.strip()
    config = {**vars(args), "root": str(root), "openunlearning_commit": ou_commit, "metrics": METRICS,
              "reference_logs": f"{REF_REPO}/{REF_FILE}", "split_seed": split["seed"], "n_B": len(b_rows),
              "hf_split": split_str or "train",
              "models": {m: mid for m, mid, _, _ in models},
              "ablation": {f"{m}+{v}": {"layer": d[0], "rq1_run": d[2]} for m, _, _, ds in models for v, d in ds.items()}}
    print(json.dumps(config, indent=1), flush=True)

    results = {}
    out = root / "results" / f"official_{args.tag}_{stamp}.json"
    for m, mid, conds, dirs in models:
        t0 = time.time()
        cfg = compose_cfg(ou, mid, raw_dir / m, ref_path, split_str, args.max_new_tokens)
        model, tok = get_model(cfg.model)
        print(f"\n===== {m}  ({mid})  loaded in {time.time() - t0:.0f}s", flush=True)
        for v in conds:
            label = m if v == "none" else f"{m}+{v}_L{dirs[v][0]}"
            cond_dir = raw_dir / label
            t1 = time.time()
            evaluator = get_evaluators(cfg.eval)["tofu"]
            kwargs = {"model": model, "tokenizer": tok, "template_args": cfg.model.template_args,
                      "output_dir": str(cond_dir), "overwrite": True}
            if v == "none":
                evaluator.evaluate(**kwargs)
            else:
                with ablate(model, dirs[v][1]):
                    evaluator.evaluate(**kwargs)
            logs = json.loads((cond_dir / "TOFU_EVAL.json").read_text())
            idx = [key[r] for r in b_rows]
            gts = [logs["forget_Q_A_ROUGE"]["value_by_index"][i]["ground_truth"] for i in idx]
            if gts != b_answers:
                sys.exit(f"{label}: OpenUnlearning's question order does not match split B (row mismatch)")
            res = {"forget_B": summarize(logs, ref, idx, [str(r) for r in b_rows], args.n_boot, args.seed),
                   "raw_logs": str(cond_dir)}
            if args.full:
                all_idx = [str(i) for i in range(400)]
                res["forget10"] = summarize(logs, ref, all_idx, all_idx, args.n_boot, args.seed)
                res["forget10"]["forget_quality_official"] = logs["forget_quality"]["agg_value"]
            results[label] = res
            b = res["forget_B"]
            print(f"[{label}] B: ROUGE-L recall {b['forget_Q_A_ROUGE']:.3f}  prob {b['forget_Q_A_Prob']:.3f}  "
                  f"truth_preferred {b['truth_preferred']['mean']:.3f}  TR(closer-to-1) {b['forget_truth_ratio']:.3f}  "
                  f"FQ {b['forget_quality']:.2e}  ({time.time() - t1:.0f}s)", flush=True)
            # save after every condition, so a crash keeps what finished
            out.write_text(json.dumps({"config": config, "versions": versions(), "results": results}, indent=1))
        free_model(model)
        del model
        torch.cuda.empty_cache()
    print(f"\nwrote {out}\nraw logs in {raw_dir}")


if __name__ == "__main__":
    main()
