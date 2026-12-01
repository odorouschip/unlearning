"""Tables and figures for the research questions (brief sections 6.5, 7).

    python code/analysis.py rq1 --methods NPO RMU

RQ1 (linear reversibility, variant U, k = 1), on the 200 held-out B questions, for each method:
  target / oracle / unlearned / unlearned+ablation / unlearned+random, and
  Recovery = (M_ablated - M_unlearned) / (M_target - M_unlearned)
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
    boots = (abl[idx].mean(1) - unl[idx].mean(1)) / (tgt[idx].mean(1) - unl[idx].mean(1))
    point = (abl.mean() - unl.mean()) / (tgt.mean() - unl.mean())
    return float(point), [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


# ----------------------------------------------------------------------------------------------- RQ1: ROUGE
def rq1_rouge(methods, root):
    base_path, base = newest(root, "baseline_*.json", lambda d: has_metric(d["results"], "target", "rougeL_recall")
                             and has_metric(d["results"], "oracle", "rougeL_recall"))
    if not base:
        print("No ROUGE baseline with target and oracle; skipping the ROUGE part.")
        return
    tgt_rows = per_question(base["generations_file"], "target", SET)
    target, oracle = base["results"]["target"][SET], base["results"]["oracle"][SET]
    rows = []
    for m in methods:
        p, d = newest(root, f"ablation_{m}_U_k1_*.json", lambda d: not d["config"].get("limit")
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
            "method": m, "checkpoint": d["config"]["unlearned_id"], "layer": L, "n": u["n"],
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
              f"random {r['random_mean']:.3f}±{r['random_sd']:.3f}  recovery {r['recovery']:+.2f} "
              f"[{r['recovery_ci_lo']:+.2f}, {r['recovery_ci_hi']:+.2f}]  ablated-oracle {r['ablated_minus_oracle']:+.3f}")
    write_csv(rows, root / "results" / "rq1_summary.csv")
    plot_bars(rows, root / "figures" / "rq1_bar", ylabel="forget-set ROUGE-L recall (split B)",
              title="RQ1: does ablating one direction restore forgotten facts?",
              metric_note="Generated answers scored by ROUGE-L recall against the true answer.")


# ------------------------------------------------------------------------------------------ RQ1: likelihood
PROB_METRICS = [("truth_preferred", "mean"), ("answer_prob", "mean"), ("truth_ratio", "gmean")]


def rq1_prob(methods, root):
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
        p, d = newest(root, f"ablation_{m}_U_k1_prob_*.json", lambda d: not d["config"].get("limit")
                      and has_metric(d["results"], "unlearned", "truth_preferred"))
        if not d:
            print(f"WARNING: no full likelihood ablation run for {m}; skipped")
            continue
        res, L = d["results"], d["selected_layer"]
        unl_rows = per_question(d["generations_file"], "unlearned", f"{SET}:prob")
        abl_rows = per_question(d["generations_file"], f"ablated_L{L}", f"{SET}:prob")
        if [r["q"] for r in unl_rows] != [r["q"] for r in tgt_rows]:
            sys.exit(f"{p.name}: question order differs from the baseline; cannot pair")
        row = {"method": m, "checkpoint": d["config"]["unlearned_id"], "layer": L, "n": res["unlearned"][SET]["n"]}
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
                  f"random {r[f'{metric}_random_mean']:.3f}±{r[f'{metric}_random_sd']:.3f}  recovery {r[f'{metric}_recovery']:+.2f} "
                  f"[{r[f'{metric}_recovery_ci_lo']:+.2f}, {r[f'{metric}_recovery_ci_hi']:+.2f}]")
    write_csv(rows, root / "results" / "rq1_prob_summary.csv")
    m = "truth_preferred"
    bars = [{"method": r["method"], "layer": r["layer"], "n": r["n"], "random_n_seeds": r["random_n_seeds"],
             "target": r[f"{m}_target"], "oracle": r[f"{m}_oracle"], "recovery": r[f"{m}_recovery"],
             "recovery_ci_lo": r[f"{m}_recovery_ci_lo"], "recovery_ci_hi": r[f"{m}_recovery_ci_hi"],
             **{f"{c}{s}": r[f"{m}_{c}{s}"] for c in ("unlearned", "ablated") for s in ("", "_ci_lo", "_ci_hi")},
             "random_mean": r[f"{m}_random_mean"], "random_sd": r[f"{m}_random_sd"]} for r in rows]
    plot_bars(bars, root / "figures" / "rq1_truth", ylabel="true answer preferred (split B)",
              title="RQ1: does the ablated model prefer the true fact?", chance=1 / 6,
              metric_note="Fraction of questions where the true answer is more likely than all 5 same-template "
                          "false ones (chance 1/6).")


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


def plot_bars(rows, out, ylabel, title, metric_note, chance=None, ymax=1.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
                         "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2})
    fig, ax = plt.subplots(figsize=(6.6, 4.5), dpi=200)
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
    for yv, style, txt in refs:
        ax.axhline(yv, color=TEXT_2, lw=1.2, ls=style, zorder=2)
        ax.text(ax.get_xlim()[1], yv + 0.012, txt, ha="right", va="bottom", fontsize=8.5, color=TEXT_2, zorder=4,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=0.5))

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
        ax.text(centers[gi], -0.165 * ymax, f"recovery {r['recovery']:+.2f}  [{r['recovery_ci_lo']:+.2f}, {r['recovery_ci_hi']:+.2f}]",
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
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, fontweight="bold", color=TEXT, y=0.995)
    fig.text(0.02, 0.015, f"{metric_note}\nVariant U (direction from the unlearned model only), k = 1, ablated at every "
             f"layer and position.\nn = {rows[0]['n']} held-out questions (split B). Whiskers: 95% bootstrap CI "
             f"(random: ±1 sd over {rows[0]['random_n_seeds']} seeds).\nRecovery = (ablated − unlearned) / "
             f"(target − unlearned). Only scores above the oracle floor count as leaked knowledge.",
             fontsize=7.2, color=TEXT_2, ha="left", va="bottom", linespacing=1.35)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.83, bottom=0.35)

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
    args = ap.parse_args()
    root = project_root(args.root)
    if args.cmd == "rq1":
        rq1_rouge(args.methods, root)
        rq1_prob(args.methods, root)


if __name__ == "__main__":
    main()
