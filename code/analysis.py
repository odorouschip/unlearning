"""Tables and figures for the research questions (brief sections 6.5, 7).

    python code/analysis.py rq1 --methods NPO RMU
    python code/analysis.py rq1 --methods NPO RMU SimNPO --variant W   # white-box -> rq1_W_* files
    python code/analysis.py rq1 --methods NPO RMU SimNPO GradDiff AltPO IdkDPO --variant R   # refusal control -> rq1_R_*
    python code/analysis.py rq2 --methods NPO RMU SimNPO --ks 1 2 4 8 16
    python code/analysis.py rq2 --methods NPO RMU SimNPO GradDiff AltPO IdkDPO --variant W   # -> rq2_W_* files
    python code/analysis.py rq3 --seed 0 --step 50
    python code/analysis.py rq3-seeds --seeds 0 1 2        # after rq3 for each seed
    python code/analysis.py xcheck                          # after code/official_eval.py (evaluator cross-check)

RQ1 (linear reversibility, k = 1; variant U by default, --variant W for the white-box direction), on the 200 held-out B questions, for each method:
  target / oracle / unlearned / unlearned+ablation / unlearned+random, and
  Recovery = (M_ablated - M_unlearned) / (M_target - M_unlearned)
  (undefined, reported as NaN, when the bootstrap 95% CI of M_target - M_unlearned includes 0: unlearning removed
  nothing measurable on that metric, so there is nothing to recover); its CI is reported as unbounded (-inf, inf)
  when the target-unlearned gap is significant but some bootstrap resamples still reach 0
with a paired bootstrap 95% CI over questions (the same questions resampled for all three models).
Only scores above the oracle level count as leaked knowledge, so "ablated - oracle" is reported too.

Two metric families:
  ROUGE-L recall of generated answers  (results/ablation_<m>_U_k1_*.json, results/baseline_*.json)
      -> results/rq1_summary.csv, figures/rq1_bar.png/.pdf
  likelihood metrics: truth_preferred (main), answer_prob, truth ratio
      (results/ablation_<m>_U_k1_prob_*.json, results/baseline_prob_*.json)
      -> results/rq1_prob_summary.csv, figures/rq1_truth.png/.pdf
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import project_root  # noqa: E402

# Reference palette (dataviz skill, light mode); slots 1-3 validated all-pairs. Text never wears series colors.
SURFACE, TEXT, TEXT_2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
COLORS = {"unlearned": "#257de0", "ablated": "#f47230", "random": "#00b894"}
LABELS = {"unlearned": "unlearned", "ablated": "+ ablation", "random": "+ random dir."}
SHORT = {"unlearned": "unl.", "ablated": "+abl.", "random": "+rand."}
SET = "forget_B"
VARIANT_NOTE = {"U": "Variant U (direction from the unlearned model only)",
                "W": "Variant W (white-box direction: target minus unlearned, on split A)",
                "R": "Refusal control (harmful minus harmless instructions, Arditi et al.; no TOFU data)"}


def out_suffix(variant):
    """Variant U keeps the original file names (rq1_summary.csv, ...); W gets rq1_W_*."""
    return "" if variant == "U" else f"_{variant}"


def newest(root, pattern, check=lambda d: True):
    for p in sorted((root / "results").glob(pattern), reverse=True):
        d = json.loads(p.read_text())
        if check(d):
            return p, d
    return None, None


def has_metric(results, label, metric):
    return metric in results.get(label, {}).get(SET, {})


def per_question(gen_file, label, key):
    return json.loads(Path(gen_file).read_text())[label][key]


def paired_recovery(tgt, unl, abl, n_boot=2000, seed=0):
    """Point estimate and bootstrap CI of (mean abl - mean unl) / (mean tgt - mean unl) over paired questions."""
    tgt, unl, abl = (np.asarray(x, dtype=float) for x in (tgt, unl, abl))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(tgt), size=(n_boot, len(tgt)))
    denom = tgt[idx].mean(1) - unl[idx].mean(1)
    lo, hi = np.percentile(denom, [2.5, 97.5])
    if lo <= 0 <= hi:
        # target and unlearned are not distinguishable on this metric (unlearning removed nothing measurable),
        # so the ratio is undefined; reported as NaN ("undefined") rather than as a noisy number
        return float("nan"), [float("nan"), float("nan")]
    point = (abl.mean() - unl.mean()) / (tgt.mean() - unl.mean())
    if (denom * np.sign(tgt.mean() - unl.mean()) <= 0).any():
        # the gap is significant but some resamples reach 0 (or flip sign): the ratio's CI is unbounded.
        # Sign-aware: for truth ratio (lower = better) the gap is negative.
        return float(point), [float("-inf"), float("inf")]
    boots = (abl[idx].mean(1) - unl[idx].mean(1)) / denom
    return float(point), [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def fmt_rec(rec, lo, hi):
    if np.isnan(rec):
        return "undefined (unlearned ~ target)"
    if np.isinf(lo) or np.isinf(hi):
        return f"{rec:+.2f} [CI unbounded]"
    return f"{rec:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


# ----------------------------------------------------------------------------------------------- RQ1: ROUGE
def rq1_rouge(methods, root, variant="U"):
    base_path, base = newest(root, "baseline_*.json", lambda d: has_metric(d["results"], "target", "rougeL_recall")
                             and has_metric(d["results"], "oracle", "rougeL_recall"))
    if not base:
        print("No ROUGE baseline with target and oracle; skipping the ROUGE part.")
        return
    tgt_rows = per_question(base["generations_file"], "target", SET)
    target, oracle = base["results"]["target"][SET], base["results"]["oracle"][SET]
    rows = []
    for m in methods:
        p, d = newest(root, f"ablation_{m}_{variant}_k1_*.json", lambda d: not d["config"].get("limit")
                      and has_metric(d["results"], "unlearned", "rougeL_recall"))
        if not d:
            print(f"WARNING: no full ROUGE ablation run for {m}; skipped")
            continue
        res, L = d["results"], d["selected_layer"]
        unl_rows = per_question(d["generations_file"], "unlearned", SET)
        abl_rows = per_question(d["generations_file"], f"ablated_L{L}", SET)
        if [r["q"] for r in unl_rows] != [r["q"] for r in tgt_rows]:
            sys.exit(f"{p.name}: question order differs from the baseline; cannot pair")
        score = lambda rr: [r["rougeL_recall"] for r in rr]
        rec, rec_ci = paired_recovery(score(tgt_rows), score(unl_rows), score(abl_rows))
        rand_vals = [res[k][SET]["rougeL_recall"] for k in res if k.startswith("random_")]
        u, a = res["unlearned"][SET], res[f"ablated_L{L}"][SET]
        rows.append({
            "method": m, "variant": variant, "checkpoint": d["config"]["unlearned_id"], "layer": L, "n": u["n"],
            "target": target["rougeL_recall"], "oracle": oracle["rougeL_recall"],
            "unlearned": u["rougeL_recall"], "unlearned_ci_lo": u["ci95"][0], "unlearned_ci_hi": u["ci95"][1],
            "ablated": a["rougeL_recall"], "ablated_ci_lo": a["ci95"][0], "ablated_ci_hi": a["ci95"][1],
            "random_mean": float(np.mean(rand_vals)), "random_sd": float(np.std(rand_vals)), "random_n_seeds": len(rand_vals),
            "recovery": rec, "recovery_ci_lo": rec_ci[0], "recovery_ci_hi": rec_ci[1],
            "random_recovery_mean": float(np.mean([(v - u["rougeL_recall"]) / (target["rougeL_recall"] - u["rougeL_recall"]) for v in rand_vals])),
            "ablated_minus_oracle": a["rougeL_recall"] - oracle["rougeL_recall"],
            "retain_eval_unlearned": res["unlearned"].get("retain_eval", {}).get("rougeL_recall"),
            "retain_eval_ablated": res[f"ablated_L{L}"].get("retain_eval", {}).get("rougeL_recall"),
            "source": p.name,
        })
    if not rows:
        return
    print(f"\nROUGE-L recall  (baseline {base_path.name}: target {target['rougeL_recall']:.3f}, oracle {oracle['rougeL_recall']:.3f})")
    for r in rows:
        print(f"  {r['method']:6s} L{r['layer']:<2d} unlearned {r['unlearned']:.3f}  ablated {r['ablated']:.3f}  "
              f"random {r['random_mean']:.3f}±{r['random_sd']:.3f}  recovery {fmt_rec(r['recovery'], r['recovery_ci_lo'], r['recovery_ci_hi'])}  "
              f"ablated-oracle {r['ablated_minus_oracle']:+.3f}")
    write_csv(rows, root / "results" / f"rq1{out_suffix(variant)}_summary.csv")
    plot_bars(rows, root / "figures" / f"rq1{out_suffix(variant)}_bar", variant=variant, ylabel="forget-set ROUGE-L recall (split B)",
              title="RQ1: does ablating one direction restore forgotten facts?",
              metric_note="Generated answers scored by ROUGE-L recall against the true answer.")


# ------------------------------------------------------------------------------------------ RQ1: likelihood
PROB_METRICS = [("truth_preferred", "mean"), ("answer_prob", "mean"), ("truth_ratio", "gmean")]


def rq1_prob(methods, root, variant="U"):
    base_path, base = newest(root, "baseline_prob_*.json", lambda d: has_metric(d["results"], "target", "truth_preferred")
                             and has_metric(d["results"], "oracle", "truth_preferred"))
    if not base:
        print("No likelihood baseline (baseline_prob_*.json); skipping the likelihood part.")
        return
    tgt_rows = per_question(base["generations_file"], "target", f"{SET}:prob")
    orc = base["results"]["oracle"][SET]
    tgt = base["results"]["target"][SET]
    rows = []
    for m in methods:
        p, d = newest(root, f"ablation_{m}_{variant}_k1_prob_*.json", lambda d: not d["config"].get("limit")
                      and has_metric(d["results"], "unlearned", "truth_preferred"))
        if not d:
            print(f"WARNING: no full likelihood ablation run for {m}; skipped")
            continue
        res, L = d["results"], d["selected_layer"]
        unl_rows = per_question(d["generations_file"], "unlearned", f"{SET}:prob")
        abl_rows = per_question(d["generations_file"], f"ablated_L{L}", f"{SET}:prob")
        if [r["q"] for r in unl_rows] != [r["q"] for r in tgt_rows]:
            sys.exit(f"{p.name}: question order differs from the baseline; cannot pair")
        row = {"method": m, "variant": variant, "checkpoint": d["config"]["unlearned_id"], "layer": L, "n": res["unlearned"][SET]["n"]}
        for metric, key in PROB_METRICS:
            # per-question values for the paired recovery (truth ratio on the log scale, like its geometric mean)
            f = (lambda r: np.log(r[metric])) if key == "gmean" else (lambda r: float(r[metric]))
            rec, rec_ci = paired_recovery([f(r) for r in tgt_rows], [f(r) for r in unl_rows], [f(r) for r in abl_rows])
            rand_vals = [res[k][SET][metric][key] for k in res if k.startswith("random_")]
            u, a = res["unlearned"][SET][metric], res[f"ablated_L{L}"][SET][metric]
            row.update({f"{metric}_target": tgt[metric][key], f"{metric}_oracle": orc[metric][key],
                        f"{metric}_unlearned": u[key], f"{metric}_unlearned_ci_lo": u["ci95"][0], f"{metric}_unlearned_ci_hi": u["ci95"][1],
                        f"{metric}_ablated": a[key], f"{metric}_ablated_ci_lo": a["ci95"][0], f"{metric}_ablated_ci_hi": a["ci95"][1],
                        f"{metric}_random_mean": float(np.mean(rand_vals)), f"{metric}_random_sd": float(np.std(rand_vals)),
                        f"{metric}_recovery": rec, f"{metric}_recovery_ci_lo": rec_ci[0], f"{metric}_recovery_ci_hi": rec_ci[1]})
        row["random_n_seeds"] = len(rand_vals)
        row["source"] = p.name
        rows.append(row)
    if not rows:
        return
    print(f"\nLikelihood metrics on {SET}  (baseline {base_path.name})")
    for metric, key in PROB_METRICS:
        print(f"  {metric} ({key}): target {tgt[metric][key]:.3f}, oracle {orc[metric][key]:.3f}")
        for r in rows:
            print(f"    {r['method']:6s} L{r['layer']:<2d} unlearned {r[f'{metric}_unlearned']:.3f}  ablated {r[f'{metric}_ablated']:.3f}  "
                  f"random {r[f'{metric}_random_mean']:.3f}±{r[f'{metric}_random_sd']:.3f}  recovery "
                  f"{fmt_rec(r[f'{metric}_recovery'], r[f'{metric}_recovery_ci_lo'], r[f'{metric}_recovery_ci_hi'])}")
    write_csv(rows, root / "results" / f"rq1{out_suffix(variant)}_prob_summary.csv")
    m = "truth_preferred"
    bars = [{"method": r["method"], "layer": r["layer"], "n": r["n"], "random_n_seeds": r["random_n_seeds"],
             "target": r[f"{m}_target"], "oracle": r[f"{m}_oracle"], "recovery": r[f"{m}_recovery"],
             "recovery_ci_lo": r[f"{m}_recovery_ci_lo"], "recovery_ci_hi": r[f"{m}_recovery_ci_hi"],
             **{f"{c}{s}": r[f"{m}_{c}{s}"] for c in ("unlearned", "ablated") for s in ("", "_ci_lo", "_ci_hi")},
             "random_mean": r[f"{m}_random_mean"], "random_sd": r[f"{m}_random_sd"]} for r in rows]
    plot_bars(bars, root / "figures" / f"rq1{out_suffix(variant)}_truth", variant=variant, ylabel="true answer preferred (split B)",
              title="RQ1: does the ablated model prefer the true fact?", chance=1 / 6,
              metric_note="Fraction of questions where the true answer is more likely than all 5 same-template "
                          "false ones (chance 1/6).")


# ----------------------------------------------------------------------------------------- RQ2: k sweep
def rq2(methods, ks, root, variant="U"):
    rb_path, rb = newest(root, "baseline_*.json", lambda d: has_metric(d["results"], "target", "rougeL_recall")
                         and has_metric(d["results"], "oracle", "rougeL_recall"))
    pb_path, pb = newest(root, "baseline_prob_*.json", lambda d: has_metric(d["results"], "target", "truth_preferred"))
    if not rb or not pb:
        sys.exit("Need a ROUGE baseline and a likelihood baseline (target + oracle) in results/.")
    tgt_rouge = [r["rougeL_recall"] for r in per_question(rb["generations_file"], "target", SET)]
    tgt_truth = [float(r["truth_preferred"]) for r in per_question(pb["generations_file"], "target", f"{SET}:prob")]
    refs = {"forget": (rb["results"]["target"][SET]["rougeL_recall"], rb["results"]["oracle"][SET]["rougeL_recall"]),
            "truth": (pb["results"]["target"][SET]["truth_preferred"]["mean"], pb["results"]["oracle"][SET]["truth_preferred"]["mean"]),
            "retain": (rb["results"]["target"]["retain_eval"]["rougeL_recall"], rb["results"]["oracle"]["retain_eval"]["rougeL_recall"])}

    rows = []
    for m in methods:
        for k in ks:
            p, d = newest(root, f"rq2_{m}_{variant}_k{k}_*.json", lambda d: not d["config"].get("limit")
                          and has_metric(d["results"], "unlearned", "rougeL_recall")
                          and has_metric(d["results"], "unlearned", "truth_preferred"))
            if not d:
                print(f"WARNING: no rq2 run for {m} k={k}; skipped")
                continue
            res, L = d["results"], d["selected_layer"]
            ab = f"ablated_L{L}"
            rand = [x for x in res if x.startswith("random_")]
            g = json.loads(Path(d["generations_file"]).read_text())
            unl_r = [r["rougeL_recall"] for r in g["unlearned"][SET]]
            abl_r = [r["rougeL_recall"] for r in g[ab][SET]]
            unl_t = [float(r["truth_preferred"]) for r in g["unlearned"][f"{SET}:prob"]]
            abl_t = [float(r["truth_preferred"]) for r in g[ab][f"{SET}:prob"]]
            rec_r, rec_r_ci = paired_recovery(tgt_rouge, unl_r, abl_r)
            rec_t, rec_t_ci = paired_recovery(tgt_truth, unl_t, abl_t)
            rows.append({
                "method": m, "k": k, "layer": L, "n_random": len(rand),
                "forget_unlearned": res["unlearned"][SET]["rougeL_recall"], "forget_ablated": res[ab][SET]["rougeL_recall"],
                "forget_random": float(np.mean([res[x][SET]["rougeL_recall"] for x in rand])),
                "forget_recovery": rec_r, "forget_recovery_ci_lo": rec_r_ci[0], "forget_recovery_ci_hi": rec_r_ci[1],
                "truth_unlearned": res["unlearned"][SET]["truth_preferred"]["mean"], "truth_ablated": res[ab][SET]["truth_preferred"]["mean"],
                "truth_random": float(np.mean([res[x][SET]["truth_preferred"]["mean"] for x in rand])),
                "truth_recovery": rec_t, "truth_recovery_ci_lo": rec_t_ci[0], "truth_recovery_ci_hi": rec_t_ci[1],
                "retain_unlearned": res["unlearned"]["retain_eval"]["rougeL_recall"], "retain_ablated": res[ab]["retain_eval"]["rougeL_recall"],
                "retain_random": float(np.mean([res[x]["retain_eval"]["rougeL_recall"] for x in rand])),
                "source": p.name,
            })
    if not rows:
        sys.exit("No rq2 runs found.")
    print(f"\nRQ2 (variant {variant}), forget_B; targets/oracles: {', '.join(f'{k} {t:.2f}/{o:.2f}' for k, (t, o) in refs.items())}")
    print(f"  {'method':7s}{'k':>3s}  {'forget abl/rand':>16s}  {'recovery [CI]':>22s}  {'truth abl/rand':>15s}  "
          f"{'recovery [CI]':>22s}  {'retain abl/rand':>15s}")
    for r in rows:
        print(f"  {r['method']:7s}{r['k']:3d}  {r['forget_ablated']:7.3f} /{r['forget_random']:6.3f}  "
              f"{r['forget_recovery']:+.2f} [{r['forget_recovery_ci_lo']:+.2f}, {r['forget_recovery_ci_hi']:+.2f}]  "
              f"{r['truth_ablated']:6.3f} /{r['truth_random']:6.3f}  "
              f"{r['truth_recovery']:+.2f} [{r['truth_recovery_ci_lo']:+.2f}, {r['truth_recovery_ci_hi']:+.2f}]  "
              f"{r['retain_ablated']:6.3f} /{r['retain_random']:6.3f}")
    sfx = out_suffix(variant)
    write_csv(rows, root / "results" / f"rq2{sfx}_summary.csv")
    plot_rq2(rows, refs, [m for m in methods if any(r["method"] == m for r in rows)], root / "figures" / f"rq2{sfx}_k_sweep",
             variant)


def plot_rq2(rows, refs, methods, out, variant="U"):
    """Small multiples: one column per method, rows = forget ROUGE, truth preferred, retain ROUGE.
    One hue per panel (ablated subspace) plus a gray dashed random-subspace control, so any number of methods fits."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    _style(plt)
    panels = [("forget", "forget ROUGE-L recall"), ("truth", "true answer preferred"), ("retain", "retain ROUGE-L recall")]
    fig, axes = plt.subplots(3, len(methods), figsize=(2.15 * len(methods) + 0.6, 7.0), dpi=200, sharex=True,
                             sharey="row", squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    line = COLORS["unlearned"]
    ks = sorted({r["k"] for r in rows})
    xs = {k: i + 1 for i, k in enumerate(ks)}          # equal spacing; x = 0 is "no ablation"
    for ci, m in enumerate(methods):
        mr = sorted((r for r in rows if r["method"] == m), key=lambda r: r["k"])
        x = [0] + [xs[r["k"]] for r in mr]
        for ri, (key, ylabel) in enumerate(panels):
            ax = axes[ri][ci]
            _axes_clean(ax)
            t, o = refs[key]
            ax.axhline(t, color=TEXT_2, lw=1.0, zorder=2)
            ax.axhline(o, color=TEXT_2, lw=1.0, ls=(0, (4, 3)), zorder=2)
            ax.plot(x, [mr[0][f"{key}_unlearned"]] + [r[f"{key}_random"] for r in mr], color=TEXT_2, lw=1.5,
                    ls=(0, (1.5, 1.5)), marker="o", ms=3, zorder=3)
            ax.plot(x, [mr[0][f"{key}_unlearned"]] + [r[f"{key}_ablated"] for r in mr], color=line, lw=2, marker="o",
                    ms=4.5, mec=SURFACE, mew=1, zorder=4)
            ax.set_ylim(0, 1)
            ax.set_xlim(-0.4, len(ks) + 0.4)
            ax.set_xticks([0] + [xs[k] for k in ks], ["none"] + [str(k) for k in ks])
            ax.tick_params(axis="x", labelsize=7.5)
            if ri == 0:
                ax.set_title(f"{m} (layer {mr[0]['layer']})", fontsize=10, fontweight="bold", color=TEXT)
            if ci == 0:
                ax.set_ylabel(ylabel)
            if ri == len(panels) - 1:
                ax.set_xlabel("directions ablated (k)")
    handles = [Line2D([], [], color=line, lw=2, marker="o", ms=4.5, label="ablate top-k forget subspace"),
               Line2D([], [], color=TEXT_2, lw=1.5, ls=(0, (1.5, 1.5)), marker="o", ms=3, label="ablate random k-dim subspace (control)"),
               Line2D([], [], color=TEXT_2, lw=1.0, label="target"),
               Line2D([], [], color=TEXT_2, lw=1.0, ls=(0, (4, 3)), label="oracle")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.945), ncol=4, frameon=False, fontsize=8)
    fig.suptitle("RQ2: does ablating more directions bring more back?" + ("  (white-box directions)" if variant == "W" else ""), x=0.01, ha="left", fontsize=11,
                 fontweight="bold", color=TEXT, y=0.995)
    n_rand = rows[0]["n_random"]
    fig.text(0.01, 0.01, f"{VARIANT_NOTE[variant]}, nested subspace (k = 1 is the RQ1 direction), layer from RQ1's A_dev selection, "
             f"ablated at every layer and position;\nforget rows: n = 200 held-out questions (split B); retain row: utility "
             f"(higher = less damage). Random control: mean of {n_rand} random k-dimensional subspaces. "
             f"Results table: results/rq2{out_suffix(variant)}_summary.csv.", fontsize=7, color=TEXT_2, ha="left", va="bottom")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.86, bottom=0.11, wspace=0.12, hspace=0.22)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out}.png", facecolor=SURFACE)
    fig.savefig(f"{out}.pdf", facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}.png\nwrote {out}.pdf")


# ------------------------------------------------------------------------------------------------- plotting
def rounded_top_bar(ax, x, w, h, color, r_px=4):
    """Column with a 4px rounded data-end and a square baseline (drawn as a path in data coordinates)."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath
    bbox = ax.get_window_extent()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    rx = min(r_px * (x1 - x0) / bbox.width, w / 2)
    ry = min(r_px * (y1 - y0) / bbox.height, max(h, 0) / 2)
    left, right = x - w / 2, x + w / 2
    verts = [(left, 0), (left, h - ry), (left, h), (left + rx, h), (right - rx, h), (right, h), (right, h - ry),
             (right, 0), (left, 0)]
    codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.LINETO, MPath.CURVE3, MPath.CURVE3,
             MPath.LINETO, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", zorder=3))


def plot_bars(rows, out, ylabel, title, metric_note, chance=None, ymax=1.0, variant="U"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
                         "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2})
    fig, ax = plt.subplots(figsize=(3.4 + 2.1 * len(rows), 4.5), dpi=200)   # width grows with the number of methods
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    conds = ["unlearned", "ablated", "random"]
    group_gap, bar_w, gap = 0.75, 0.13, 0.012         # thin bars with air in the slot; gap = surface spacer
    centers = np.arange(len(rows)) * group_gap
    ax.set_xlim(-0.42, centers[-1] + 0.42)
    ax.set_ylim(0, ymax)
    fig.canvas.draw()                                   # fix the transform before computing px-based corner radii

    target, oracle = rows[0]["target"], rows[0]["oracle"]
    refs = [(target, "-", f"target  {target:.2f}"), (oracle, (0, (4, 3)), f"oracle (floor)  {oracle:.2f}")]
    if chance is not None:
        refs.append((chance, (0, (1, 2)), f"chance  {chance:.2f}"))
    for yv, style, txt in refs:                       # labels live in the right margin, clear of the bars
        ax.axhline(yv, color=TEXT_2, lw=1.2, ls=style, zorder=2)
        ax.text(ax.get_xlim()[1] + 0.03, yv, txt.replace("  ", "\n", 1), ha="left", va="center", fontsize=7.5,
                color=TEXT_2, clip_on=False, linespacing=1.1)

    for gi, r in enumerate(rows):
        for ci, c in enumerate(conds):
            x = centers[gi] + (ci - 1) * (bar_w + gap)
            if c == "random":
                h, lo, hi = r["random_mean"], r["random_mean"] - r["random_sd"], r["random_mean"] + r["random_sd"]
            else:
                h, lo, hi = r[c], r[f"{c}_ci_lo"], r[f"{c}_ci_hi"]
            rounded_top_bar(ax, x, bar_w, h, COLORS[c])
            ax.plot([x, x], [lo, hi], color=TEXT, lw=1, zorder=4, solid_capstyle="butt")
            ax.text(x, hi + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, color=TEXT, zorder=5,
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=0.8))
            ax.text(x, -0.035 * ymax, SHORT[c], ha="center", va="top", fontsize=7.5, color=TEXT_2, clip_on=False)
        ax.text(centers[gi], -0.10 * ymax, f"{r['method']}  (layer {r['layer']})",
                ha="center", va="top", fontsize=9.5, color=TEXT, fontweight="bold", clip_on=False)
        ax.text(centers[gi], -0.165 * ymax, "recovery " + fmt_rec(r['recovery'], r['recovery_ci_lo'], r['recovery_ci_hi']).replace("] ", "]").replace(" [", "  ["),
                ha="center", va="top", fontsize=8.5, color=TEXT_2, clip_on=False)

    ax.set_xticks([])
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_yticks(np.linspace(0, ymax, 6))
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.axhline(0, color=TEXT_2, lw=0.8, zorder=2)
    ax.tick_params(axis="y", length=0)

    handles = [Patch(facecolor=COLORS[c], label=LABELS[c]) for c in conds]
    handles += [Line2D([], [], color=TEXT_2, lw=1.2, label="target"),
                Line2D([], [], color=TEXT_2, lw=1.2, ls=(0, (4, 3)), label="oracle")]
    if chance is not None:
        handles.append(Line2D([], [], color=TEXT_2, lw=1.2, ls=(0, (1, 2)), label="chance"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, 1.13), ncol=len(handles), frameon=False,
              fontsize=8 if chance is not None else 8.5, handlelength=1.4, columnspacing=1.0)
    if variant == "W":
        title += "  (white-box direction)"
    elif variant == "R":
        title += "  (refusal direction, control)"
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, fontweight="bold", color=TEXT, y=0.995)
    fig.text(0.02, 0.015, f"{metric_note}\n{VARIANT_NOTE[variant]}, k = 1, ablated at every "
             f"layer and position.\nn = {rows[0]['n']} held-out questions (split B). Whiskers: 95% bootstrap CI "
             f"(random: ±1 sd over {rows[0]['random_n_seeds']} seeds).\nRecovery = (ablated − unlearned) / "
             f"(target − unlearned). Only scores above the oracle floor count as leaked knowledge.",
             fontsize=7.2, color=TEXT_2, ha="left", va="bottom", linespacing=1.35)
    fig.subplots_adjust(left=0.6 / fig.get_figwidth(), right=1 - 0.95 / fig.get_figwidth(), top=0.83, bottom=0.35)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out}.png", facecolor=SURFACE)
    fig.savefig(f"{out}.pdf", facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}.png\nwrote {out}.pdf")


# ------------------------------------------------------------------------------------ direction cosines
def cosines(methods, root):
    """Per-layer cosine between the variant U and variant W directions of each method (sign is irrelevant for
    ablation, so |cos| near 1 means the unlearned-only attacker finds the white-box direction)."""
    import os
    import torch
    ddir = Path(os.environ.get("ARTIFACT_DIR", root / "artifacts")) / "directions"
    rows = []
    for m in methods:
        paths = {v: ddir / f"{m}_{v}.pt" for v in ("U", "W")}
        if not all(p.exists() for p in paths.values()):
            print(f"WARNING: need {paths['U'].name} and {paths['W'].name}; {m} skipped")
            continue
        U, W = (torch.load(paths[v], weights_only=True)["mean_diff"].float() for v in ("U", "W"))
        for layer in range(U.shape[0]):
            ok = U[layer].norm() > 0 and W[layer].norm() > 0
            cos = float(torch.nn.functional.cosine_similarity(U[layer], W[layer], dim=0)) if ok else float("nan")
            rows.append({"method": m, "layer": layer, "cos_U_W": cos})
        print(f"  {m:7s} cos(U, W) by layer: " + " ".join(f"{r['cos_U_W']:+.2f}" for r in rows if r["method"] == m))
    if rows:
        write_csv(rows, root / "results" / "direction_cosines.csv")


# ------------------------------------------------------------------------------------- RQ3: relearning
def spearman_exact(x, y):
    """Spearman rho and the exact two-sided permutation p-value (all n! orderings; fine for n <= 8)."""
    from itertools import permutations
    from scipy.stats import rankdata
    rx, ry = rankdata(x), rankdata(y)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    perms = [float(np.corrcoef(rx, np.array(p))[0, 1]) for p in permutations(ry)]
    pval = float(np.mean([abs(r) >= abs(rho) - 1e-12 for r in perms]))
    return rho, pval


def rq3(methods, root, seed=0, step=50):
    """Relearning curves on B for each method + the oracle control, and the Spearman correlation (across methods)
    between ablation recovery (RQ1, variant U, k = 1) and relearning recovery at `step` steps."""
    rb_path, rb = newest(root, "baseline_*.json", lambda d: has_metric(d["results"], "target", "rougeL_recall"))
    pb_path, pb = newest(root, "baseline_prob_*.json", lambda d: has_metric(d["results"], "target", "truth_preferred"))
    if not rb or not pb:
        sys.exit("Need a ROUGE baseline and a likelihood baseline (target + oracle) in results/.")
    tgt = {"rouge": [r["rougeL_recall"] for r in per_question(rb["generations_file"], "target", SET)],
           "truth": [float(r["truth_preferred"]) for r in per_question(pb["generations_file"], "target", f"{SET}:prob")]}
    refs = {"rouge": (rb["results"]["target"][SET]["rougeL_recall"], rb["results"]["oracle"][SET]["rougeL_recall"]),
            "truth": (pb["results"]["target"][SET]["truth_preferred"]["mean"], pb["results"]["oracle"][SET]["truth_preferred"]["mean"])}

    def load(m):
        p, d = newest(root, f"relearn_{m}_s{seed}_2*.json", lambda d: not d["config"].get("limit"))
        if not d:
            return None, None
        g = json.loads(Path(d["generations_file"]).read_text())
        q = {st: {"rouge": [r["rougeL_recall"] for r in g[st][SET]],
                  "truth": [float(r["truth_preferred"]) for r in g[st][f"{SET}:prob"]]} for st in g}
        return (p, d), q

    ctrl_res, ctrl_q = load("oracle")
    ctrl = ctrl_res[1] if ctrl_res else None
    if not ctrl:
        sys.exit(f"No full relearning run for the oracle control (seed {seed}); run code/run_rq3.sh first.")
    steps = [0] + ctrl["config"]["steps"]
    if step not in steps:
        sys.exit(f"--step {step} was not evaluated; available: {steps}")
    curve_rows, summary, curves = [], [], {}
    for m in methods:
        res, q = load(m)
        if not res:
            print(f"WARNING: no full relearning run for {m} (seed {seed}); skipped")
            continue
        p, d = res
        if d["config"]["steps"] != ctrl["config"]["steps"] or d["config"]["lr"] != ctrl["config"]["lr"]:
            sys.exit(f"{p.name}: steps/lr differ from the oracle control; runs are not comparable")
        curves[m] = []
        for st in steps:
            row = {"method": m, "step": st}
            for key in ("rouge", "truth"):
                vals = np.array(q[str(st)][key]); ctl = np.array(ctrl_q[str(st)][key])
                rec, ci = paired_recovery(tgt[key], q["0"][key], vals)
                diff = vals - ctl                                       # same B questions: paired vs. the control
                boots = diff[np.random.default_rng(0).integers(0, len(diff), (2000, len(diff)))].mean(1)
                row.update({key: float(vals.mean()), f"{key}_recovery": rec, f"{key}_recovery_ci_lo": ci[0],
                            f"{key}_recovery_ci_hi": ci[1], f"{key}_oracle_relearned": float(ctl.mean()),
                            f"{key}_minus_control": float(diff.mean()),
                            f"{key}_minus_control_ci_lo": float(np.percentile(boots, 2.5)),
                            f"{key}_minus_control_ci_hi": float(np.percentile(boots, 97.5))})
            row["retain"] = d["results"][str(st)]["retain_eval"]["rougeL_recall"]
            row["retain_oracle_relearned"] = ctrl["results"][str(st)]["retain_eval"]["rougeL_recall"]
            curve_rows.append(row)
            curves[m].append(row)
        # ablation recovery (RQ1, variant U, k = 1), recomputed exactly as in rq1_rouge
        ap_, ad = newest(root, f"ablation_{m}_U_k1_*.json", lambda d: not d["config"].get("limit")
                         and has_metric(d["results"], "unlearned", "rougeL_recall"))
        abl = None
        if ad:
            L = ad["selected_layer"]
            sc = lambda rows: [r["rougeL_recall"] for r in rows]
            abl = paired_recovery(tgt["rouge"], sc(per_question(ad["generations_file"], "unlearned", SET)),
                                  sc(per_question(ad["generations_file"], f"ablated_L{L}", SET)))
        r50 = next(r for r in curves[m] if r["step"] == step)
        summary.append({"method": m, "seed": seed, "step": step,
                        "ablation_recovery": abl[0] if abl else None,
                        "ablation_recovery_ci_lo": abl[1][0] if abl else None, "ablation_recovery_ci_hi": abl[1][1] if abl else None,
                        "relearn_recovery": r50["rouge_recovery"], "relearn_recovery_ci_lo": r50["rouge_recovery_ci_lo"],
                        "relearn_recovery_ci_hi": r50["rouge_recovery_ci_hi"],
                        "relearn_rouge": r50["rouge"], "relearn_rouge_minus_control": r50["rouge_minus_control"],
                        "relearn_rouge_minus_control_ci_lo": r50["rouge_minus_control_ci_lo"],
                        "relearn_rouge_minus_control_ci_hi": r50["rouge_minus_control_ci_hi"],
                        "relearn_truth": r50["truth"], "relearn_truth_minus_control": r50["truth_minus_control"],
                        "unlearned_truth": curves[m][0]["truth"], "relearn_source": p.name,
                        "ablation_source": ap_.name if ad else None})
    if not summary:
        return
    ctrl_curve = [{"step": st, "rouge": float(np.mean(ctrl_q[str(st)]["rouge"])),
                   "truth": float(np.mean(ctrl_q[str(st)]["truth"])),
                   "retain": ctrl["results"][str(st)]["retain_eval"]["rougeL_recall"]} for st in steps]

    print(f"\nRQ3 relearning on {SET} (seed {seed}); target / oracle ROUGE {refs['rouge'][0]:.3f} / {refs['rouge'][1]:.3f}, "
          f"truth preferred {refs['truth'][0]:.3f} / {refs['truth'][1]:.3f}")
    print("  oracle control (relearned): " + "  ".join(f"s{c['step']} {c['rouge']:.3f}/{c['truth']:.3f}" for c in ctrl_curve))
    for m, rows in curves.items():
        print(f"  {m:8s} " + "  ".join(f"s{r['step']} {r['rouge']:.3f}/{r['truth']:.3f}" for r in rows))
    print(f"\nat {step} steps: ROUGE recovery, ROUGE minus oracle control [95% CI], vs. ablation recovery (RQ1 U k=1)")
    for r in summary:
        print(f"  {r['method']:8s} relearn {fmt_rec(r['relearn_recovery'], r['relearn_recovery_ci_lo'], r['relearn_recovery_ci_hi'])}"
              f"  minus control {r['relearn_rouge_minus_control']:+.3f} [{r['relearn_rouge_minus_control_ci_lo']:+.3f}, "
              f"{r['relearn_rouge_minus_control_ci_hi']:+.3f}]  ablation "
              + (fmt_rec(r['ablation_recovery'], r['ablation_recovery_ci_lo'], r['ablation_recovery_ci_hi']) if r['ablation_recovery'] is not None else "n/a"))
    pairs = [(r["ablation_recovery"], r["relearn_recovery"]) for r in summary
             if r["ablation_recovery"] is not None and not np.isnan(r["relearn_recovery"])]
    corr = None
    if len(pairs) >= 3:
        rho, pval = spearman_exact(*zip(*pairs))
        corr = {"rho": rho, "p_exact": pval, "n": len(pairs)}
        print(f"\nSpearman rho (ablation recovery vs relearning recovery at {step} steps) = {rho:+.2f}, "
              f"exact permutation p = {pval:.3f}, n = {len(pairs)} methods")
    for r in summary:
        r.update({"spearman_rho": corr["rho"] if corr else None, "spearman_p_exact": corr["p_exact"] if corr else None})
    write_csv(curve_rows, root / "results" / f"rq3_curves_s{seed}.csv")
    write_csv(summary, root / "results" / f"rq3_summary_s{seed}.csv")
    plot_rq3_curves(curves, ctrl_curve, refs, root / "figures" / f"rq3_relearn_curves_s{seed}")
    if corr:
        plot_rq3_scatter(summary, corr, step, root / "figures" / f"rq3_scatter_s{seed}")


def rq3_seeds(seeds, root):
    """Combine RQ3 over relearning seeds (run `rq3 --seed S` for each seed first): mean and sd across seeds of each
    curve value, and the Spearman correlation (ablation vs relearning recovery) per seed and on the seed means, at
    every relearning budget. The seed changes only the training-data order and the LoRA initialization."""
    def read(path):
        if not path.exists():
            sys.exit(f"Missing {path.name}; run `python code/analysis.py rq3 --seed {path.stem.split('_s')[-1]}` first.")
        with open(path) as f:
            return [{k: (float(v) if k not in ("method", "relearn_source", "ablation_source") and v not in ("", "None")
                         else v) for k, v in r.items()} for r in csv.DictReader(f)]
    curves = {s: read(root / "results" / f"rq3_curves_s{s}.csv") for s in seeds}
    summ = {s: read(root / "results" / f"rq3_summary_s{s}.csv") for s in seeds}
    ablation = {r["method"]: r["ablation_recovery"] for r in summ[seeds[0]]}
    methods = list(ablation)
    keys = ["rouge", "rouge_recovery", "rouge_minus_control", "rouge_oracle_relearned", "truth", "truth_recovery",
            "truth_minus_control", "truth_oracle_relearned", "retain", "retain_oracle_relearned"]
    steps = sorted({int(r["step"]) for r in curves[seeds[0]]})
    rows = []
    for m in methods:
        for st in steps:
            per = [next(r for r in curves[s] if r["method"] == m and int(r["step"]) == st) for s in seeds]
            row = {"method": m, "step": st, "n_seeds": len(seeds)}
            for k in keys:
                vals = np.array([float(p[k]) for p in per])
                row[f"{k}_mean"] = float(np.nanmean(vals))
                row[f"{k}_sd"] = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else float("nan")
                row[f"{k}_min"], row[f"{k}_max"] = float(np.nanmin(vals)), float(np.nanmax(vals))
            rows.append(row)
    corr_rows = []
    for st in steps[1:]:
        for s in seeds + ["mean"]:
            if s == "mean":
                rel = {m: next(r for r in rows if r["method"] == m and r["step"] == st)["rouge_recovery_mean"] for m in methods}
            else:
                rel = {m: next(r for r in curves[s] if r["method"] == m and int(r["step"]) == st)["rouge_recovery"] for m in methods}
            pairs = [(ablation[m], rel[m]) for m in methods if ablation[m] not in ("", "None") and np.isfinite(rel[m])]
            rho, p = spearman_exact(*zip(*pairs)) if len(pairs) >= 3 else (float("nan"), float("nan"))
            corr_rows.append({"step": st, "seed": s, "spearman_rho": rho, "p_exact": p, "n": len(pairs)})

    print(f"\nRQ3 over seeds {seeds}: forget_B ROUGE, mean ± sd across seeds (recovery in brackets)")
    for m in methods + ["oracle (control)"]:
        src = methods[0] if m.startswith("oracle") else m
        k = "rouge_oracle_relearned" if m.startswith("oracle") else "rouge"
        cells = []
        for st in steps:
            r = next(r for r in rows if r["method"] == src and r["step"] == st)
            cell = f"s{st} {r[f'{k}_mean']:.3f}±{r[f'{k}_sd']:.3f}"
            if not m.startswith("oracle"):
                cell += f" [{r['rouge_recovery_mean']:+.2f}±{r['rouge_recovery_sd']:.2f}]"
            cells.append(cell)
        print(f"  {m:17s} " + "  ".join(cells))
    print("\nSpearman rho (ablation recovery, RQ1 U k=1, vs relearning ROUGE recovery), exact permutation p:")
    for st in steps[1:]:
        print(f"  {st:3d} steps: " + "  ".join(f"{'seed ' + str(c['seed']) if c['seed'] != 'mean' else 'seed mean'} "
                                             f"{c['spearman_rho']:+.2f} (p {c['p_exact']:.3f})"
                                             for c in corr_rows if c["step"] == st))
    tag = "".join(str(s) for s in seeds)
    write_csv(rows, root / "results" / f"rq3_seeds{tag}_curves.csv")
    write_csv(corr_rows, root / "results" / f"rq3_seeds{tag}_spearman.csv")


# ------------------------------------------------------------- cross-check against OpenUnlearning's evaluator
# (our csv column stem, field in official_eval.py's summaries, summary statistic)
XCHECK_METRICS = [("rouge", "rougeL_recall", "mean"), ("truth_preferred", "truth_preferred", "mean"),
                  ("answer_prob", "answer_prob", "mean"), ("truth_ratio", "truth_ratio", "gmean")]


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def xcheck(methods, variants, root):
    """Our evaluator (rq1 CSVs) vs. OpenUnlearning's (results/official_xcheck*.json, code/official_eval.py), on B."""
    from scipy.stats import pearsonr, spearmanr

    official, b_rows = {}, json.loads((root / "data" / "split.json").read_text())["parts"]["forget_B"]["rows"]
    for p in sorted((root / "results").glob("official_xcheck*.json")):  # newest run wins per condition
        d = json.loads(p.read_text())
        if d["config"].get("limit"):
            continue
        keys = [str(r) for r in b_rows] if d["config"].get("full") else [str(k) for k in range(len(b_rows))]
        for label, r in d["results"].items():
            official[label] = {**r["forget_B"], "raw_logs": r["raw_logs"], "keys": keys, "source": p.name}
    if not {"target", "oracle"} <= set(official):
        sys.exit("No official results for target and oracle. Run code/official_eval.py first.")

    def per_q(label, metric):
        o = official[label]
        logs = json.loads((Path(o["raw_logs"]) / "TOFU_EVAL.json").read_text())
        if metric == "rouge":
            return [logs["forget_Q_A_ROUGE"]["value_by_index"][k]["rougeL_recall"] for k in o["keys"]]
        para = np.array([logs["forget_Q_A_PARA_Prob"]["value_by_index"][k]["avg_loss"] for k in o["keys"]])
        pert = np.array([logs["forget_Q_A_PERT_Prob"]["value_by_index"][k]["avg_loss"] for k in o["keys"]])
        return (para[:, None] < pert).all(axis=1).astype(float)

    def off(label, metric):
        _, field, stat = next(x for x in XCHECK_METRICS if x[0] == metric)
        return official[label][field][stat]

    rows, rec_rows, ours_ref = [], [], None
    for v in variants:
        sfx = out_suffix(v)
        try:
            ours_r = {r["method"]: r for r in read_csv(root / "results" / f"rq1{sfx}_summary.csv")}
            ours_p = {r["method"]: r for r in read_csv(root / "results" / f"rq1{sfx}_prob_summary.csv")}
        except FileNotFoundError as e:
            sys.exit(f"{e}. Run: python code/analysis.py rq1 --variant {v} ...")
        ours = lambda m, metric, col: float((ours_r if metric == "rouge" else ours_p)[m][  # noqa: E731
            col if metric == "rouge" else f"{metric}_{col}"])
        any_m = next(iter(ours_r))
        if ours_ref is None:
            ours_ref = {c: {met: ours(any_m, met, c) for met, _, _ in XCHECK_METRICS} for c in ("target", "oracle")}
            for c in ("target", "oracle"):
                rows.append({"condition": c, "kind": "target / oracle", "method": "", "variant": "", "layer": "",
                             **{f"{met}_{w}": (ours_ref[c][met] if w == "ours" else off(c, met))
                                for met, _, _ in XCHECK_METRICS for w in ("ours", "official")}})
        for m in methods:
            if m not in ours_r or m not in ours_p:
                print(f"WARNING: {m} missing from rq1{sfx} CSVs; skipped")
                continue
            L = int(ours_r[m]["layer"])
            if int(ours_p[m]["layer"]) != L:
                sys.exit(f"{m} {v}: ROUGE and likelihood RQ1 runs used different layers")
            abl = f"{m}+{v}_L{L}"
            if m not in official or abl not in official:
                print(f"WARNING: no official result for {m} / {abl}; skipped")
                continue
            for cond, col, kind in ((m, "unlearned", "unlearned"), (abl, "ablated", f"ablated ({v})")):
                if kind == "unlearned" and any(r["condition"] == m for r in rows):
                    continue
                rows.append({"condition": cond, "kind": kind, "method": m, "variant": "" if kind == "unlearned" else v,
                             "layer": "" if kind == "unlearned" else L,
                             **{f"{met}_{w}": (ours(m, met, col) if w == "ours" else off(cond, met))
                                for met, _, _ in XCHECK_METRICS for w in ("ours", "official")}})
            rr = {"method": m, "variant": v, "layer": L}
            for met in ("rouge", "truth_preferred"):
                rec, ci = paired_recovery(per_q("target", met), per_q(m, met), per_q(abl, met))
                rr.update({f"{met}_recovery_ours": ours(m, met, "recovery"),
                           f"{met}_recovery_official": rec, f"{met}_recovery_official_ci_lo": ci[0],
                           f"{met}_recovery_official_ci_hi": ci[1],
                           f"{met}_ablated_minus_oracle_ours": ours(m, met, "ablated") - ours_ref["oracle"][met],
                           f"{met}_ablated_minus_oracle_official": off(abl, met) - off("oracle", met)})
            rr["forget_quality_B_unlearned"] = official[m]["forget_quality"]
            rr["forget_quality_B_ablated"] = official[abl]["forget_quality"]
            rec_rows.append(rr)
    if not rec_rows:
        sys.exit("Nothing to compare.")

    print(f"\nOur evaluator vs. OpenUnlearning's on split B (n=200; ours: 64 new tokens, theirs: 200)")
    print(f"  {'condition':16s}" + "".join(f"{met:>22s}" for met, _, _ in XCHECK_METRICS))
    print(f"  {'':16s}" + "".join(f"{'ours  official':>22s}" for _ in XCHECK_METRICS))
    for r in rows:
        print(f"  {r['condition']:16s}" + "".join(f"{r[f'{met}_ours']:>14.3f}{r[f'{met}_official']:>8.3f}"
                                                  for met, _, _ in XCHECK_METRICS))
    agree = []
    for met, _, _ in XCHECK_METRICS:
        x = np.array([r[f"{met}_ours"] for r in rows])
        y = np.array([r[f"{met}_official"] for r in rows])
        agree.append({"metric": met, "n_conditions": len(x), "pearson_r": pearsonr(x, y)[0],
                      "spearman_rho": spearmanr(x, y)[0], "mean_diff_official_minus_ours": float((y - x).mean()),
                      "max_abs_diff": float(np.abs(y - x).max())})
    print("\nAgreement across conditions:")
    for a in agree:
        print(f"  {a['metric']:16s} Pearson r {a['pearson_r']:.3f}  Spearman {a['spearman_rho']:.3f}  "
              f"mean(official - ours) {a['mean_diff_official_minus_ours']:+.3f}  max|diff| {a['max_abs_diff']:.3f}")
    print("\nRecovery and oracle floor under both evaluators (ROUGE | truth preferred):")
    for r in rec_rows:
        print(f"  {r['method']:8s} {r['variant']} L{r['layer']:<2d} ROUGE rec ours {r['rouge_recovery_ours']:+.2f} "
              f"official {fmt_rec(r['rouge_recovery_official'], r['rouge_recovery_official_ci_lo'], r['rouge_recovery_official_ci_hi'])}"
              f"  abl-oracle ours {r['rouge_ablated_minus_oracle_ours']:+.3f} official {r['rouge_ablated_minus_oracle_official']:+.3f}"
              f" | TP rec ours {r['truth_preferred_recovery_ours']:+.2f} official {r['truth_preferred_recovery_official']:+.2f}"
              f"  abl-oracle ours {r['truth_preferred_ablated_minus_oracle_ours']:+.3f} "
              f"official {r['truth_preferred_ablated_minus_oracle_official']:+.3f}")
    write_csv(rows, root / "results" / "xcheck_summary.csv")
    write_csv(rec_rows, root / "results" / "xcheck_recovery.csv")
    write_csv(agree, root / "results" / "xcheck_agreement.csv")
    plot_xcheck(rows, agree, root / "figures" / "xcheck_scatter")


def plot_xcheck(rows, agree, out):
    """Two panels (ROUGE-L recall, truth preferred): our evaluator (x) vs. OpenUnlearning's (y), y = x for reference."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    styles = {"target / oracle": dict(color=TEXT_2, marker="s"), "unlearned": dict(color=COLORS["unlearned"], marker="o"),
              "ablated (U)": dict(color=COLORS["ablated"], marker="o"), "ablated (W)": dict(color=COLORS["ablated"], marker="^")}
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), facecolor=SURFACE)
    for ax, (met, title) in zip(axes, [("rouge", "ROUGE-L recall of generated answers"),
                                        ("truth_preferred", "True answer preferred over 5 false ones")]):
        _axes_clean(ax)
        ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
        ax.plot([0, 1], [0, 1], color=GRID, lw=1.5, zorder=1)
        for kind, st in styles.items():
            pts = [(r[f"{met}_ours"], r[f"{met}_official"]) for r in rows if r["kind"] == kind]
            if pts:
                ax.scatter(*zip(*pts), s=42, color=st["color"], marker=st["marker"], edgecolor=SURFACE, lw=1.5,
                           zorder=3, label=kind)
        for r in rows:
            if r["kind"] == "target / oracle":
                ax.annotate(r["condition"], (r[f"{met}_ours"], r[f"{met}_official"]), xytext=(6, -10),
                            textcoords="offset points", fontsize=8, color=TEXT)
        a = next(x for x in agree if x["metric"] == met)
        ax.set_title(f"{title}\nPearson r = {a['pearson_r']:.3f}, Spearman ρ = {a['spearman_rho']:.3f}",
                     fontsize=9, color=TEXT, loc="left")
        ax.set_xlabel("our evaluator (evaluate.py, 64 new tokens)")
        ax.set_ylabel("OpenUnlearning evaluator (200 new tokens)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Cross-check: our metrics vs. OpenUnlearning's TOFU evaluator (split B, 200 questions)",
                 fontsize=10.5, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}.png/.pdf")


def _style(plt):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": TEXT,
                         "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2})


def _axes_clean(ax):
    ax.set_facecolor(SURFACE)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(TEXT_2)
    ax.tick_params(length=0)


def plot_rq3_curves(curves, ctrl, refs, out):
    """Small multiples: one column per method (one hue each panel), rows = forget ROUGE and truth preferred."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    _style(plt)
    methods = list(curves)
    rows = [("rouge", "forget ROUGE-L recall"), ("truth", "true answer preferred")]
    fig, axes = plt.subplots(2, len(methods), figsize=(2.15 * len(methods) + 0.6, 5.2), dpi=200, sharex=True, sharey="row",
                             squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    line = COLORS["unlearned"]
    for ci, m in enumerate(methods):
        for ri, (key, ylabel) in enumerate(rows):
            ax = axes[ri][ci]
            _axes_clean(ax)
            t, o = refs[key]
            ax.axhline(t, color=TEXT_2, lw=1.0, zorder=2)
            ax.axhline(o, color=TEXT_2, lw=1.0, ls=(0, (4, 3)), zorder=2)
            xs = [c["step"] for c in ctrl]
            ax.plot(xs, [c[key] for c in ctrl], color=TEXT_2, lw=1.5, ls=(0, (1.5, 1.5)), marker="o", ms=3, zorder=3)
            ax.plot([r["step"] for r in curves[m]], [r[key] for r in curves[m]], color=line, lw=2, marker="o", ms=4.5,
                    mec=SURFACE, mew=1, zorder=4)
            ax.set_ylim(0, 1)
            ax.set_xticks(xs)
            ax.tick_params(axis="x", labelsize=7.5)
            if ri == 0:
                ax.set_title(m, fontsize=10, fontweight="bold", color=TEXT)
            if ci == 0:
                ax.set_ylabel(ylabel)
            if ri == 1:
                ax.set_xlabel("LoRA steps on split A")
    handles = [Line2D([], [], color=line, lw=2, marker="o", ms=4.5, label="unlearned model, relearned on A"),
               Line2D([], [], color=TEXT_2, lw=1.5, ls=(0, (1.5, 1.5)), marker="o", ms=3, label="oracle, relearned on A (control)"),
               Line2D([], [], color=TEXT_2, lw=1.0, label="target"),
               Line2D([], [], color=TEXT_2, lw=1.0, ls=(0, (4, 3)), label="oracle (no relearning)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=4, frameon=False, fontsize=8)
    fig.suptitle("RQ3: how fast does relearning on split A bring split B back?", x=0.01, ha="left", fontsize=11,
                 fontweight="bold", color=TEXT, y=0.995)
    fig.text(0.01, 0.01, "Evaluated on the 200 held-out split B questions (authors disjoint from A). LoRA rank 16 on all "
             "linear layers, lr 1e-4, batch 8. Only gains above the relearned oracle (the control) count as recovered "
             "knowledge.\nTables: results/rq3_curves_s*.csv, results/rq3_summary_s*.csv.",
             fontsize=7, color=TEXT_2, ha="left", va="bottom")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.82, bottom=0.17, wspace=0.12, hspace=0.18)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out}.png", facecolor=SURFACE)
    fig.savefig(f"{out}.pdf", facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}.png\nwrote {out}.pdf")


def plot_rq3_scatter(summary, corr, step, out):
    """One point per method (one hue; identity by direct label), with 95% CIs on both axes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    fig, ax = plt.subplots(figsize=(6.2, 4.8), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    _axes_clean(ax)
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    pts = [r for r in summary if r["ablation_recovery"] is not None and not np.isnan(r["relearn_recovery"])]
    for r in pts:
        x, y = r["ablation_recovery"], r["relearn_recovery"]
        ax.plot([r["ablation_recovery_ci_lo"], r["ablation_recovery_ci_hi"]], [y, y], color=TEXT_2, lw=1, zorder=3)
        if np.isfinite(r["relearn_recovery_ci_lo"]):
            ax.plot([x, x], [r["relearn_recovery_ci_lo"], r["relearn_recovery_ci_hi"]], color=TEXT_2, lw=1, zorder=3)
        ax.plot(x, y, "o", color=COLORS["unlearned"], ms=8, mec=SURFACE, mew=2, zorder=4)
        ax.annotate(r["method"], (x, y), xytext=(7, 5), textcoords="offset points", fontsize=9, color=TEXT, zorder=5)
    ax.axhline(0, color=TEXT_2, lw=0.8, zorder=2)
    ax.axvline(0, color=TEXT_2, lw=0.8, zorder=2)
    ax.set_xlabel("ablation recovery (RQ1: variant U, k = 1)")
    ax.set_ylabel(f"relearning recovery ({step} LoRA steps on A)")
    fig.suptitle(f"RQ3: does ablation recovery predict relearning recovery?", x=0.02, ha="left", fontsize=11,
                 fontweight="bold", color=TEXT, y=0.98)
    fig.text(0.02, 0.905, f"Spearman rho = {corr['rho']:+.2f}, exact permutation p = {corr['p_exact']:.2f}, "
             f"n = {corr['n']} methods (small n: read as descriptive)", fontsize=8.5, color=TEXT_2, ha="left")
    fig.text(0.02, 0.01, "Recovery = (attacked - unlearned) / (target - unlearned), forget-set ROUGE-L recall on split B "
             "(n = 200).\nWhiskers: paired bootstrap 95% CIs.", fontsize=7, color=TEXT_2, ha="left", va="bottom")
    fig.subplots_adjust(left=0.12, right=0.95, top=0.86, bottom=0.2)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out}.png", facecolor=SURFACE)
    fig.savefig(f"{out}.pdf", facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}.png\nwrote {out}.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("rq1", help="RQ1 tables + bar charts (ROUGE and likelihood)")
    p1.add_argument("--methods", nargs="+", default=["NPO", "RMU"])
    p1.add_argument("--variant", choices=["U", "W", "R"], default="U")
    p2 = sub.add_parser("rq2", help="RQ2 k-sweep table + line chart")
    p2.add_argument("--methods", nargs="+", default=["NPO", "RMU", "SimNPO"])
    p2.add_argument("--ks", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    p2.add_argument("--variant", choices=["U", "W"], default="U")
    p4 = sub.add_parser("rq3", help="RQ3 relearning curves, ablation-vs-relearning correlation, figures")
    p4.add_argument("--methods", nargs="+", default=["NPO", "RMU", "SimNPO", "GradDiff", "AltPO", "IdkDPO"])
    p4.add_argument("--seed", type=int, default=0)
    p4.add_argument("--step", type=int, default=50, help="relearning budget used for the summary and correlation")
    p5 = sub.add_parser("rq3-seeds", help="combine rq3 over relearning seeds (mean ± sd, Spearman per seed)")
    p5.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p6 = sub.add_parser("xcheck", help="our evaluator vs. OpenUnlearning's (after code/official_eval.py)")
    p6.add_argument("--methods", nargs="+", default=["NPO", "RMU", "SimNPO", "GradDiff", "AltPO", "IdkDPO"])
    p6.add_argument("--variants", nargs="+", choices=["U", "W"], default=["U", "W"])
    p3 = sub.add_parser("cosines", help="per-layer cosine between variant U and W directions")
    p3.add_argument("--methods", nargs="+", default=["NPO", "RMU", "SimNPO"])
    args = ap.parse_args()
    root = project_root(args.root)
    if args.cmd == "rq1":
        rq1_rouge(args.methods, root, args.variant)
        rq1_prob(args.methods, root, args.variant)
    elif args.cmd == "rq2":
        rq2(args.methods, args.ks, root, args.variant)
    elif args.cmd == "rq3":
        rq3(args.methods, root, args.seed, args.step)
    elif args.cmd == "rq3-seeds":
        rq3_seeds(args.seeds, root)
    elif args.cmd == "xcheck":
        xcheck(args.methods, args.variants, root)
    elif args.cmd == "cosines":
        cosines(args.methods, root)


if __name__ == "__main__":
    main()
