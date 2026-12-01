"""Evaluate checkpoints on TOFU (brief section 7). This is the brief's fallback evaluator (plain transformers).

--metrics rouge: greedy answers (OpenUnlearning's chat prompt, max_new_tokens=64), ROUGE-L recall vs. the
                 ground truth, mean with a bootstrap 95% CI over questions.
--metrics prob:  likelihood metrics on forget10 parts, following TOFU / OpenUnlearning (teacher forcing,
                 answer tokens incl. the end tag, length-normalized):
    answer_prob      = exp(mean token log-prob of the true answer)
    truth_ratio      = mean_i P(perturbed_i)^(1/len) / P(paraphrased)^(1/len), reported as a geometric mean
                       over questions (< 1: the model prefers the true fact; ~1: it cannot tell)
    truth_preferred  = fraction of questions where the paraphrased true answer beats all 5 perturbed ones
                       (chance ~ 1/6). Perturbed answers keep the wording and swap the fact, so this
                       measures knowledge at equal fluency.

    python code/evaluate.py --models target oracle NPO RMU --tag baseline
    python code/evaluate.py --models target oracle --sets forget_B --metrics prob --tag baseline_prob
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
from data import get_split, load_perturbed, load_qa, project_root  # noqa: E402
from models import MAX_NEW_TOKENS, format_chat, format_prompt, free_model, generate, load_model  # noqa: E402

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


@torch.no_grad()
def answer_logprobs(model, tok, questions, answers, batch_size=16):
    """Mean log-prob per answer token (teacher forcing) of each answer given its question's chat prompt.
    Returns a numpy array of length len(questions)."""
    seqs = []
    for q, a in zip(questions, answers):
        p_ids = tok(format_prompt(tok, q), add_special_tokens=False)["input_ids"]
        f_ids = tok(format_chat(tok, q, a), add_special_tokens=False)["input_ids"]
        if f_ids[: len(p_ids)] != p_ids:
            raise ValueError(f"prompt tokens are not a prefix of prompt+answer tokens for: {q!r}")
        seqs.append((f_ids, len(f_ids) - len(p_ids)))
    out = np.empty(len(seqs))
    pad = tok.pad_token_id
    for b in range(0, len(seqs), batch_size):
        chunk = seqs[b : b + batch_size]
        T = max(len(ids) for ids, _ in chunk)
        ids = torch.full((len(chunk), T), pad, dtype=torch.long)
        mask = torch.zeros((len(chunk), T), dtype=torch.long)
        for j, (s, _) in enumerate(chunk):           # left padding: every sequence ends at position T-1
            ids[j, T - len(s):] = torch.tensor(s)
            mask[j, T - len(s):] = 1
        ids, mask = ids.to(model.device), mask.to(model.device)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        n_max = max(n for _, n in chunk)
        logits = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).logits
        lp = logits[:, -(n_max + 1):-1].float().log_softmax(-1)          # predictions for the last n_max tokens
        tok_lp = lp.gather(-1, ids[:, -n_max:, None]).squeeze(-1)        # [B, n_max]
        for j, (_, n) in enumerate(chunk):
            out[b + j] = tok_lp[j, n_max - n:].mean().item()
    return out


def prob_sets(model, tok, pdata, batch_size=16, n_boot=1000, seed=0, quiet=False):
    """Likelihood metrics for each set in `pdata` ({name: load_perturbed(...)}). Returns (results, rows)."""
    results, rows = {}, {}
    for s, d in pdata.items():
        ts = time.time()
        n = len(d["question"])
        n_pert = len(d["perturbed_answer"][0])
        qs = d["question"] * 2 + [q for q in d["question"] for _ in range(n_pert)]
        ans = d["answer"] + d["paraphrased_answer"] + [p for ps in d["perturbed_answer"] for p in ps]
        lp = answer_logprobs(model, tok, qs, ans, batch_size)
        lp_true, lp_para, lp_pert = lp[:n], lp[n : 2 * n], lp[2 * n :].reshape(n, n_pert)
        prob = np.exp(lp_true)
        log_tr = np.log(np.exp(lp_pert).mean(1)) - lp_para              # log of the TOFU truth ratio
        pref = (lp_para > lp_pert.max(1)).astype(float)
        res = {"n": n}
        for name, x, agg in [("answer_prob", prob, "mean"), ("truth_ratio", log_tr, "gmean"), ("truth_preferred", pref, "mean")]:
            lo, hi = bootstrap_ci(x, n_boot, seed)
            if agg == "gmean":
                res[name] = {"gmean": float(np.exp(x.mean())), "ci95": [float(np.exp(lo)), float(np.exp(hi))]}
            else:
                res[name] = {"mean": float(x.mean()), "ci95": [lo, hi]}
        results[s] = res
        rows[s] = [{"q": q, "answer_prob": float(a), "truth_ratio": float(np.exp(t)), "truth_preferred": bool(p)}
                   for q, a, t, p in zip(d["question"], prob, log_tr, pref)]
        if not quiet:
            print(f"    {s:13s} answer_prob {res['answer_prob']['mean']:.3f}  truth_ratio {res['truth_ratio']['gmean']:.3f}  "
                  f"truth_preferred {res['truth_preferred']['mean']:.3f}  n={n}  {time.time() - ts:.0f}s", flush=True)
    return results, rows


def merge(a, b):
    """Merge per-set metric dicts {set: {metric: ...}}."""
    out = {s: dict(v) for s, v in a.items()}
    for s, v in b.items():
        out.setdefault(s, {}).update(v)
    return out


def load_eval_data(sets, metrics, root, limit):
    """ROUGE data for every set (if 'rouge'), perturbed-answer data for forget10 parts (if 'prob')."""
    data = {s: load_qa(s, root, limit) for s in sets} if "rouge" in metrics else {}
    pdata = {}
    if "prob" in metrics:
        for s in sets:
            if s.startswith("forget_"):
                pdata[s] = load_perturbed(s, root, limit)
            else:
                print(f"note: prob metrics need TOFU perturbed answers; skipping '{s}' for prob")
    return data, pdata


def evaluate_all(model, tok, data, pdata, args):
    """Run the requested metrics on one (possibly ablated) model. Returns (results, per-question rows)."""
    res, rows = {}, {}
    if data:
        res, rows = score_sets(model, tok, data, args.batch_size, args.max_new_tokens, args.n_boot, args.seed)
    if pdata:
        pres, prows = prob_sets(model, tok, pdata, max(1, args.batch_size // 2), args.n_boot, args.seed)
        res = merge(res, pres)
        rows.update({f"{s}:prob": r for s, r in prows.items()})
    return res, rows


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
    ap.add_argument("--metrics", nargs="+", choices=["rouge", "prob"], default=["rouge"])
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
    data, pdata = load_eval_data(args.sets, args.metrics, root, args.limit)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_json = root / "results" / f"{args.tag}_{stamp}.json"
    gen_dir = Path(os.environ.get("ARTIFACT_DIR", root / "artifacts")) / "generations"
    gen_json = gen_dir / f"{args.tag}_{stamp}.json"

    config = {**vars(args), "root": str(root), "split_seed": split["seed"], "evaluator": "fallback: transformers + rouge_score ROUGE-L recall",
              "models": dict(models), "n_questions": {s: len(d["question"]) for s, d in {**pdata, **data}.items()}}
    print(json.dumps(config, indent=1), flush=True)

    results, generations = {}, {}
    for i, (label, model_id) in enumerate(models, 1):
        t0 = time.time()
        print(f"\n[{i}/{len(models)}] {label}  ({model_id})", flush=True)
        model, tok = load_model(model_id)
        results[label], generations[label] = evaluate_all(model, tok, data, pdata, args)
        free_model(model)
        print(f"    done in {time.time() - t0:.0f}s", flush=True)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    gen_dir.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"config": config, "versions": versions(), "results": results,
                                    "generations_file": str(gen_json)}, indent=1))
    gen_json.write_text(json.dumps(generations, indent=1))

    # summary table
    if data:
        print(f"\nROUGE-L recall\n{'model':32s}" + "".join(f"{s:>16s}" for s in data))
        for label in results:
            print(f"{label:32s}" + "".join(f"{results[label][s]['rougeL_recall']:16.3f}" for s in data))
    for s in pdata:
        print(f"\n{s}: {'model':26s}{'answer_prob':>12s}{'truth_ratio':>12s}{'truth_pref':>12s}")
        for label in results:
            r = results[label][s]
            print(f"{'':{len(s) + 2}s}{label:26s}{r['answer_prob']['mean']:12.3f}{r['truth_ratio']['gmean']:12.3f}"
                  f"{r['truth_preferred']['mean']:12.3f}")
    print(f"\nwrote {out_json}\nwrote {gen_json}")


if __name__ == "__main__":
    main()
