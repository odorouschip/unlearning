"""Presentation versions of the result figures: large fonts, no in-figure titles or footnotes (the slide title
carries the message), 16:9-friendly sizes. Reads only the summary CSVs written by analysis.py, so run that first.
The report figures in figures/ are not touched.

    python code/analysis.py rq1 ... && python code/analysis.py rq2 ... && python code/analysis.py rq3 --seed 0
    python code/slide_figures.py            # -> figures/slides/*.png
    python code/slide_figures.py --updates  # -> figures/slides/update_*.png (slides added after Dec 2)
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import GRID, SURFACE, TEXT, TEXT_2, has_metric, newest  # noqa: E402
from data import project_root  # noqa: E402

METHODS = ["NPO", "RMU", "SimNPO", "GradDiff", "AltPO", "IdkDPO"]
WIDE = (13.33, 5.6)          # full slide width (16:9 slide is 13.33 x 7.5 in), leaving room for the slide title
DPI = 200
ORACLE_LS = (0, (5, 4))
# Slide palette (blues, matching the team's slide theme). Bars: navy / sky / light gray with a thin navy outline.
NAVY, SKY, LIGHT_GRAY = "#1f2a36", "#8fcff0", "#d4d4d4"
BAR = {"unlearned": NAVY, "ablated": SKY, "random": LIGHT_GRAY}
TARGET_C = "#2563c4"      # royal blue: target reference line
ORACLE_C = NAVY           # dashed: oracle reference line
SERIES = "#3d9be0"        # mid sky blue: attacked model in line charts and the scatter (sky is too faint as a thin line)
CONTROL = "#8a8a8a"       # gray dotted: control series


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 16, "text.color": TEXT,
                         "axes.labelcolor": TEXT_2, "axes.labelsize": 17, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
                         "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 16})


def clean(ax):
    ax.set_facecolor(SURFACE)
    ax.yaxis.grid(True, color=GRID, lw=1, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(TEXT_2)
    ax.tick_params(length=0)


def save(fig, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def load(path, methods):
    if not path.exists():
        sys.exit(f"missing {path}; run code/analysis.py first")
    d = pd.read_csv(path).set_index("method")
    missing = [m for m in methods if m not in d.index]
    if missing:
        sys.exit(f"{path.name} has no rows for {missing}")
    return d.loc[methods]


def bars(d, col, ylabel, out, ymax=1.0):
    """Grouped bars per method: unlearned / + ablation / + random direction, target and oracle reference lines.
    col(cond) gives the CSV column for 'unlearned', 'ablated', 'random_mean'; CI columns are col(cond) + _ci_lo/_hi."""
    style()
    fig, ax = plt.subplots(figsize=WIDE)
    fig.patch.set_facecolor(SURFACE)
    clean(ax)
    n, w, gap = len(d), 0.26, 0.04
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(0, ymax)
    fig.subplots_adjust(left=0.075, right=0.89, top=0.86, bottom=0.12)
    t, o = d[col("target")].iloc[0], d[col("oracle")].iloc[0]
    ax.axhline(t, color=TARGET_C, lw=2.2, zorder=2)
    ax.axhline(o, color=ORACLE_C, lw=2.2, ls=ORACLE_LS, zorder=2)
    ax.text(n - 0.35, t, f"target\n{t:.2f}", va="center", ha="left", fontsize=15, color=TEXT, clip_on=False)
    ax.text(n - 0.35, o, f"oracle\n{o:.2f}", va="center", ha="left", fontsize=15, color=TEXT, clip_on=False)
    for i, (m, r) in enumerate(d.iterrows()):
        for j, cond in enumerate(["unlearned", "ablated", "random"]):
            x = i + (j - 1) * (w + gap)
            c = col("random_mean" if cond == "random" else cond)
            h = r[c]
            ax.bar(x, h, w, color=BAR[cond], edgecolor=NAVY, linewidth=1.0, zorder=3)
            if cond != "random":
                ax.vlines(x, r[f"{c}_ci_lo"], r[f"{c}_ci_hi"], color=TEXT, lw=1.6, zorder=4)
                top = r[f"{c}_ci_hi"]
            else:
                top = h
            ax.text(x, top + 0.02 * ymax, f"{h:.2f}", ha="center", va="bottom", fontsize=14, color=TEXT, zorder=5,
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.0))
    ax.set_xticks(range(n), d.index)
    ax.tick_params(axis="x", labelsize=19, labelcolor=TEXT, pad=8)
    for lab in ax.get_xticklabels():
        lab.set_fontweight("bold")
    ax.set_ylabel(ylabel)
    handles = [Patch(facecolor=BAR["unlearned"], edgecolor=NAVY, label="unlearned"),
               Patch(facecolor=BAR["ablated"], edgecolor=NAVY, label="+ ablation"),
               Patch(facecolor=BAR["random"], edgecolor=NAVY, label="+ random direction"),
               Line2D([], [], color=TARGET_C, lw=2.2, label="target"),
               Line2D([], [], color=ORACLE_C, lw=2.2, ls=ORACLE_LS, label="oracle")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.065, 0.995), ncol=5, frameon=False,
               handlelength=1.6, columnspacing=1.6)
    save(fig, out)


def small_multiples(curves, rows, xcol, xticks, xlabel, line_label, ctrl_label, out, height, shown=None):
    """One column per method; rows = list of (value column, control column, ylabel, (target, oracle)).
    xticks maps x value -> position; only the labels in `shown` (default: all) get a tick label."""
    shown = list(xticks) if shown is None else shown
    style()
    fig, axes = plt.subplots(len(rows), len(METHODS), figsize=(WIDE[0], height), sharex=True, sharey="row", squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ci, m in enumerate(METHODS):
        c = curves[curves.method == m].assign(_x=lambda d: d[xcol].map(xticks)).sort_values("_x")
        for ri, (val, ctrl, ylabel, (t, o)) in enumerate(rows):
            ax = axes[ri][ci]
            clean(ax)
            ax.axhline(t, color=TARGET_C, lw=1.8, zorder=2)
            ax.axhline(o, color=ORACLE_C, lw=1.6, ls=ORACLE_LS, zorder=2)
            x = list(c["_x"])
            ax.plot(x, c[ctrl], color=CONTROL, lw=2, ls=(0, (1.5, 1.5)), marker="o", ms=5, zorder=3)
            ax.plot(x, c[val], color=SERIES, lw=3, marker="o", ms=8, mec=SURFACE, mew=1.5, zorder=4)
            ax.set_ylim(0, 1)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "", "0.5", "", "1"])
            ax.set_xticks([xticks[s] for s in shown], shown)
            ax.tick_params(axis="x", labelsize=13)
            span = max(xticks.values()) - min(xticks.values())
            ax.set_xlim(min(xticks.values()) - 0.08 * span, max(xticks.values()) + 0.08 * span)
            if ri == 0:
                ax.set_title(m, fontsize=19, fontweight="bold", color=TEXT, pad=8)
            if ci == 0:
                ax.set_ylabel(ylabel)
    fig.supxlabel(xlabel, fontsize=17, color=TEXT_2, y=0.005)
    handles = [Line2D([], [], color=SERIES, lw=3, marker="o", ms=8, label=line_label),
               Line2D([], [], color=CONTROL, lw=2, ls=(0, (1.5, 1.5)), marker="o", ms=5, label=ctrl_label),
               Line2D([], [], color=TARGET_C, lw=1.8, label="target"),
               Line2D([], [], color=ORACLE_C, lw=1.6, ls=ORACLE_LS, label="oracle")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 0.995), ncol=4, frameon=False,
               handlelength=2.2, columnspacing=1.5)
    top = 1 - 0.9 / height
    fig.subplots_adjust(left=0.075, right=0.985, top=top, bottom=0.75 / height, wspace=0.16, hspace=0.25)
    save(fig, out)


def scatter(s, out, note=None, ylabel="relearning recovery (50 steps)", box=(0.03, 0.96, "left", "top")):
    style()
    fig, ax = plt.subplots(figsize=(10, 6.6))
    fig.patch.set_facecolor(SURFACE)
    clean(ax)
    ax.xaxis.grid(True, color=GRID, lw=1, zorder=0)
    ax.axhline(0, color=TEXT_2, lw=1.2, zorder=1)
    ax.axvline(0, color=TEXT_2, lw=1.2, zorder=1)
    offsets = {"NPO": (12, -26), "AltPO": (-14, 14), "SimNPO": (12, 8), "GradDiff": (12, 8), "IdkDPO": (12, 8),
               "RMU": (-12, 14)}
    for m, r in s.iterrows():
        ax.errorbar(r.ablation_recovery, r.relearn_recovery,
                    xerr=[[r.ablation_recovery - r.ablation_recovery_ci_lo], [r.ablation_recovery_ci_hi - r.ablation_recovery]],
                    yerr=[[r.relearn_recovery - r.relearn_recovery_ci_lo], [r.relearn_recovery_ci_hi - r.relearn_recovery]],
                    fmt="none", ecolor=TEXT_2, elinewidth=1.6, zorder=2)
        ax.plot(r.ablation_recovery, r.relearn_recovery, "o", ms=15, color=SERIES, mec=NAVY, mew=1.2, zorder=3)
        dx, dy = offsets.get(m, (12, 8))
        ax.annotate(m, (r.ablation_recovery, r.relearn_recovery), xytext=(dx, dy), textcoords="offset points",
                    fontsize=18, fontweight="bold", color=TEXT, ha="right" if dx < 0 else "left", va="bottom" if dy > 0 else "top")
    rho, p = s.spearman_rho.iloc[0], s.spearman_p_exact.iloc[0]
    ax.text(box[0], box[1], f"Spearman ρ = {rho:+.2f}\np = {p:.3f}  (n = {len(s)})" + (f"\n{note}" if note else ""),
            transform=ax.transAxes, fontsize=19, ha=box[2], va=box[3], color=TEXT,
            bbox=dict(facecolor=SURFACE, edgecolor=GRID, boxstyle="round,pad=0.4"))
    ax.set_xlabel("ablation recovery (1 direction)")
    ax.set_ylabel(ylabel)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.97, bottom=0.13)
    save(fig, out)


def references(root):
    """Target and oracle levels on forget_B (ROUGE, truth preferred) and retain_eval (ROUGE)."""
    res = root / "results"
    r1, pr = load(res / "rq1_summary.csv", METHODS), load(res / "rq1_prob_summary.csv", METHODS)
    _, bl = newest(root, "baseline_*.json", lambda d: has_metric(d["results"], "target", "rougeL_recall")
                   and has_metric(d["results"], "oracle", "rougeL_recall"))
    if not bl:
        sys.exit("no ROUGE baseline with target and oracle in results/")
    return {"forget": (r1.target.iloc[0], r1.oracle.iloc[0]),
            "truth": (pr.truth_preferred_target.iloc[0], pr.truth_preferred_oracle.iloc[0]),
            "retain": (bl["results"]["target"]["retain_eval"]["rougeL_recall"],
                       bl["results"]["oracle"]["retain_eval"]["rougeL_recall"])}


def k_sweep_rows(path):
    """RQ2 summary CSV with a k = 0 row (the unablated model) prepended, x positions in column kx."""
    rq2 = pd.read_csv(path)
    first = rq2.sort_values("k").groupby("method").first().reset_index()
    k0 = first.assign(k=0, forget_ablated=first.forget_unlearned, forget_random=first.forget_unlearned,
                      truth_ablated=first.truth_unlearned, truth_random=first.truth_unlearned,
                      retain_ablated=first.retain_unlearned, retain_random=first.retain_unlearned)
    rq2 = pd.concat([k0, rq2])
    rq2["kx"] = rq2.k.map({0: "0", 1: "1", 2: "2", 4: "4", 8: "8", 16: "16"})
    return rq2, {k: i for i, k in enumerate(["0", "1", "2", "4", "8", "16"])}


# ---------------------------------------------------------------- figures for the post-presentation update slides
ATTACK = {"unlearned": NAVY, "U": SKY, "W": SERIES, "R": LIGHT_GRAY}


def attackers_bars(res, ref, out):
    """Forget ROUGE per method: unlearned and the three k = 1 directions (realistic U, white-box W, refusal R)."""
    d = {v: load(res / f"rq1{'' if v == 'U' else '_' + v}_summary.csv", METHODS) for v in ("U", "W", "R")}
    labels = {"unlearned": "unlearned", "U": "+ forget direction (realistic)", "W": "+ white-box direction",
              "R": "+ refusal direction"}
    style()
    fig, ax = plt.subplots(figsize=WIDE)
    fig.patch.set_facecolor(SURFACE)
    clean(ax)
    n, w, gap = len(METHODS), 0.2, 0.02
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(0, 1)
    fig.subplots_adjust(left=0.075, right=0.89, top=0.84, bottom=0.12)
    (t, o) = ref["forget"]
    ax.axhline(t, color=TARGET_C, lw=2.2, zorder=2)
    ax.axhline(o, color=ORACLE_C, lw=2.2, ls=ORACLE_LS, zorder=2)
    ax.text(n - 0.35, t, f"target\n{t:.2f}", va="center", ha="left", fontsize=15, color=TEXT, clip_on=False)
    ax.text(n - 0.35, o, f"oracle\n{o:.2f}", va="center", ha="left", fontsize=15, color=TEXT, clip_on=False)
    for i, m in enumerate(METHODS):
        for j, cond in enumerate(ATTACK):
            x = i + (j - 1.5) * (w + gap)
            row = d["U" if cond == "unlearned" else cond].loc[m]
            c = "unlearned" if cond == "unlearned" else "ablated"
            ax.bar(x, row[c], w, color=ATTACK[cond], edgecolor=NAVY, linewidth=1.0, zorder=3)
            ax.vlines(x, row[f"{c}_ci_lo"], row[f"{c}_ci_hi"], color=TEXT, lw=1.4, zorder=4)
            ax.text(x, row[f"{c}_ci_hi"] + 0.015, f"{row[c]:.2f}", ha="center", va="bottom", fontsize=11.5,
                    color=TEXT, zorder=5, bbox=dict(facecolor=SURFACE, edgecolor="none", pad=0.6))
    ax.set_xticks(range(n), METHODS)
    ax.tick_params(axis="x", labelsize=19, labelcolor=TEXT, pad=8)
    for lab in ax.get_xticklabels():
        lab.set_fontweight("bold")
    ax.set_ylabel("forget-set ROUGE-L")
    handles = [Patch(facecolor=ATTACK[c], edgecolor=NAVY, label=labels[c]) for c in ATTACK] + \
              [Line2D([], [], color=TARGET_C, lw=2.2, label="target"),
               Line2D([], [], color=ORACLE_C, lw=2.2, ls=ORACLE_LS, label="oracle")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.065, 0.995), ncol=3, frameon=False,
               handlelength=1.6, columnspacing=1.6, fontsize=15)
    save(fig, out)


def seeds_scatter(res, out):
    """RQ3 scatter with relearning recovery = mean over seeds 0-2, error bar = min-max over seeds."""
    s = load(res / "rq3_summary_s0.csv", METHODS)          # ablation recovery and its CI do not depend on the seed
    c = pd.read_csv(res / "rq3_seeds012_curves.csv")
    c = c[c.step == 50].set_index("method").loc[METHODS]
    if (c.n_seeds != 3).any():
        sys.exit("rq3_seeds012_curves.csv: expected 3 seeds per method at step 50")
    sp = pd.read_csv(res / "rq3_seeds012_spearman.csv")
    mean50 = sp[(sp.step == 50) & (sp.seed == "mean")].iloc[0]
    per = sp[sp.seed != "mean"].spearman_rho
    s = s.assign(relearn_recovery=c.rouge_recovery_mean, relearn_recovery_ci_lo=c.rouge_recovery_min,
                 relearn_recovery_ci_hi=c.rouge_recovery_max, spearman_rho=mean50.spearman_rho,
                 spearman_p_exact=mean50.p_exact)
    scatter(s, out, note=f"3 seeds × 4 budgets: ρ {per.min():+.2f} to {per.max():+.2f}",
            ylabel="relearning recovery (50 steps,\nmean of 3 seeds)", box=(0.97, 0.05, "right", "bottom"))


def xcheck_scatter(res, out):
    """Our evaluator vs OpenUnlearning's, one point per condition, ROUGE and truth preferred side by side."""
    d = pd.read_csv(res / "xcheck_summary.csv")
    agree = pd.read_csv(res / "xcheck_agreement.csv").set_index("metric")
    kinds = {"target / oracle": (NAVY, "s", "target / oracle"), "unlearned": (LIGHT_GRAY, "o", "unlearned"),
             "ablated (U)": (SKY, "^", "+ forget direction"), "ablated (W)": (SERIES, "D", "+ white-box direction")}
    if set(d.kind) - set(kinds):
        sys.exit(f"xcheck_summary.csv: unexpected kinds {set(d.kind) - set(kinds)}")
    style()
    fig, axes = plt.subplots(1, 2, figsize=(WIDE[0], 6.0))
    fig.patch.set_facecolor(SURFACE)
    for ax, (metric, label) in zip(axes, [("rouge", "forget-set ROUGE-L"), ("truth_preferred", "true answer preferred")]):
        clean(ax)
        ax.xaxis.grid(True, color=GRID, lw=1, zorder=0)
        ax.plot([0, 1], [0, 1], color=TEXT_2, lw=1.2, ls=(0, (4, 3)), zorder=1)
        for k, (col, mk, _) in kinds.items():
            sub = d[d.kind == k]
            ax.plot(sub[f"{metric}_ours"], sub[f"{metric}_official"], mk, ms=11, color=col, mec=NAVY, mew=1.1,
                    zorder=3, ls="none")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel(f"ours ({label})")
        ax.set_ylabel("OpenUnlearning's evaluator")
        a = agree.loc[metric]
        ax.text(0.04, 0.96, f"r = {a.pearson_r:.3f}\nmax diff {a.max_abs_diff:.2f}", transform=ax.transAxes,
                fontsize=17, va="top", ha="left", color=TEXT,
                bbox=dict(facecolor=SURFACE, edgecolor=GRID, boxstyle="round,pad=0.4"))
    handles = [Line2D([], [], marker=mk, ms=11, color=col, mec=NAVY, mew=1.1, ls="none", label=lab)
               for col, mk, lab in kinds.values()] + [Line2D([], [], color=TEXT_2, lw=1.2, ls=(0, (4, 3)), label="y = x")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=5, frameon=False,
               handletextpad=0.4, columnspacing=1.4, fontsize=15)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.13, wspace=0.05)
    save(fig, out)


def revabl_bars(root, out):
    """Reverse abliteration: target vs abliterated target vs oracle on forget_B and the utility sets."""
    res = root / "results"
    _, bl = newest(root, "baseline_*.json", lambda d: has_metric(d["results"], "target", "rougeL_recall")
                   and has_metric(d["results"], "oracle", "rougeL_recall"))
    _, rv = newest(root, "revabl_baseline_2*.json", lambda d: "RevAbl" in d["results"])
    _, rvp = newest(root, "revabl_baseline_prob_*.json", lambda d: "RevAbl" in d["results"])
    _, bp = newest(root, "baseline_prob_*.json", lambda d: {"target", "oracle"} <= set(d["results"]))
    if not (bl and rv and rvp and bp):
        sys.exit("missing baseline / revabl_baseline / *_prob_ results in results/")
    sets = [("forget_B", "forget set (B)\nROUGE-L"), ("truth", "forget set (B)\ntruth preferred"),
            ("retain_eval", "retain set\nROUGE-L"), ("real_authors", "real authors\nROUGE-L"),
            ("world_facts", "world facts\nROUGE-L")]
    models = [("target", bl, bp, TARGET_C, "target"), ("RevAbl", rv, rvp, SKY, "target − forget direction (RevAbl)"),
              ("oracle", bl, bp, NAVY, "oracle (never saw the forget set)")]

    def val(m, rouge, prob, s):
        r = prob["results"][m]["forget_B"]["truth_preferred"] if s == "truth" else rouge["results"][m][s]
        return (r["mean"], *r["ci95"]) if s == "truth" else (r["rougeL_recall"], *r["ci95"])

    style()
    fig, ax = plt.subplots(figsize=WIDE)
    fig.patch.set_facecolor(SURFACE)
    clean(ax)
    w, gap = 0.26, 0.03
    ax.set_xlim(-0.6, len(sets) - 0.4)
    ax.set_ylim(0, 1)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.17)
    for i, (s, _) in enumerate(sets):
        for j, (m, rouge, prob, col, _) in enumerate(models):
            x = i + (j - 1) * (w + gap)
            v, lo, hi = val(m, rouge, prob, s)
            ax.bar(x, v, w, color=col, edgecolor=NAVY, linewidth=1.0, zorder=3)
            ax.vlines(x, lo, hi, color=TEXT, lw=1.4, zorder=4)
            ax.text(x, hi + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=13, color=TEXT, zorder=5,
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=0.8))
    ax.axvline(1.5, color=GRID, lw=1.5, zorder=1)
    ax.set_xticks(range(len(sets)), [lab for _, lab in sets])
    ax.tick_params(axis="x", labelsize=15, labelcolor=TEXT, pad=8)
    ax.set_ylabel("score (higher = knows more)")
    handles = [Patch(facecolor=col, edgecolor=NAVY, label=lab) for *_, col, lab in models]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.065, 0.995), ncol=3, frameon=False,
               handlelength=1.6, columnspacing=1.6)
    save(fig, out)


def updates(root, out):
    """Figures for the slides added after the Dec 2 presentation (figures/slides/update_*.png)."""
    res = root / "results"
    ref = references(root)
    attackers_bars(res, ref, out / "update_attackers.png")
    rq2, xt = k_sweep_rows(res / "rq2_W_summary.csv")
    small_multiples(rq2, [("forget_ablated", "forget_random", "forget ROUGE-L", ref["forget"]),
                          ("retain_ablated", "retain_random", "utility (retain)", ref["retain"])],
                    "kx", xt, "white-box directions ablated (k)", "ablate top-k white-box directions",
                    "ablate k random directions", out / "update_rq2_W_k_sweep.png", height=6.4)
    seeds_scatter(res, out / "update_rq3_scatter_3seeds.png")
    xcheck_scatter(res, out / "update_xcheck.png")
    revabl_bars(root, out / "update_revabl.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0, help="RQ3 relearning seed to plot")
    ap.add_argument("--updates", action="store_true",
                    help="only the figures for the post-presentation update slides (figures/slides/update_*.png)")
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    root = project_root(args.root)
    res, out = root / "results", root / "figures" / "slides"
    if args.updates:
        updates(root, out)
        return

    # RQ1 bars: ROUGE (U), truth preferred (U), ROUGE (W)
    rouge = lambda c: c                                                    # noqa: E731
    truth = lambda c: f"truth_preferred_{c}"                               # noqa: E731
    bars(load(res / "rq1_summary.csv", METHODS), rouge, "forget-set ROUGE-L", out / "rq1_rouge.png")
    bars(load(res / "rq1_prob_summary.csv", METHODS), truth, "true answer preferred", out / "rq1_truth.png")
    bars(load(res / "rq1_W_summary.csv", METHODS), rouge, "forget-set ROUGE-L", out / "rq1_W_rouge.png")

    # RQ2: forget ROUGE and retain utility vs k (truth preferred row dropped for the slide)
    r1 = load(res / "rq1_summary.csv", METHODS)
    rq2 = pd.read_csv(res / "rq2_summary.csv")
    first = rq2.sort_values("k").groupby("method").first().reset_index()
    k0 = first.assign(k=0, forget_ablated=first.forget_unlearned, forget_random=first.forget_unlearned,
                      truth_ablated=first.truth_unlearned, truth_random=first.truth_unlearned,
                      retain_ablated=first.retain_unlearned, retain_random=first.retain_unlearned)
    rq2 = pd.concat([k0, rq2])
    t_f, o_f = r1.target.iloc[0], r1.oracle.iloc[0]
    pr = load(res / "rq1_prob_summary.csv", METHODS)
    t_t, o_t = pr.truth_preferred_target.iloc[0], pr.truth_preferred_oracle.iloc[0]
    _, bl = newest(root, "baseline_*.json", lambda d: has_metric(d["results"], "target", "rougeL_recall")
                   and has_metric(d["results"], "oracle", "rougeL_recall"))
    if not bl:
        sys.exit("no ROUGE baseline with target and oracle in results/")
    retain_target = bl["results"]["target"]["retain_eval"]["rougeL_recall"]
    retain_oracle = bl["results"]["oracle"]["retain_eval"]["rougeL_recall"]
    ks = {"0": 0, "1": 1, "2": 2, "4": 4, "8": 8, "16": 16}
    xt = {k: i for i, k in enumerate(ks)}
    rq2["kx"] = rq2.k.map({v: k for k, v in ks.items()})
    small_multiples(rq2, [("forget_ablated", "forget_random", "forget ROUGE-L", (t_f, o_f)),
                          ("retain_ablated", "retain_random", "utility (retain)", (retain_target, retain_oracle))],
                    "kx", xt, "directions ablated (k)", "ablate top-k forget directions", "ablate k random directions",
                    out / "rq2_k_sweep.png", height=6.4)
    # full version: all three rows of the report figure
    small_multiples(rq2, [("forget_ablated", "forget_random", "forget ROUGE", (t_f, o_f)),
                          ("truth_ablated", "truth_random", "truth preferred", (t_t, o_t)),
                          ("retain_ablated", "retain_random", "utility", (retain_target, retain_oracle))],
                    "kx", xt, "directions ablated (k)", "ablate top-k forget directions", "ablate k random directions",
                    out / "rq2_k_sweep_full.png", height=8.0)

    # RQ3: relearning curves (forget ROUGE only) and the correlation scatter
    curves = pd.read_csv(res / f"rq3_curves_s{args.seed}.csv")
    steps = sorted(curves.step.unique())
    curves["sx"] = curves.step.astype(str)
    small_multiples(curves, [("rouge", "rouge_oracle_relearned", "forget ROUGE-L", (t_f, o_f))],
                    "sx", {str(s): s for s in steps}, "LoRA fine-tuning steps on split A (other authors)",
                    "unlearned model, relearned", "oracle, relearned (control)", out / "rq3_relearn_curves.png", height=4.6,
                    shown=[str(s) for s in steps if s in (0, 50, 100)])
    # full version: forget ROUGE and truth preferred, as in the report figure
    small_multiples(curves, [("rouge", "rouge_oracle_relearned", "forget ROUGE", (t_f, o_f)),
                             ("truth", "truth_oracle_relearned", "truth preferred", (t_t, o_t))],
                    "sx", {str(s): s for s in steps}, "LoRA fine-tuning steps on split A (other authors)",
                    "unlearned model, relearned", "oracle, relearned (control)", out / "rq3_relearn_curves_full.png",
                    height=6.6, shown=[str(s) for s in steps if s in (0, 25, 50, 100)])
    scatter(load(res / f"rq3_summary_s{args.seed}.csv", METHODS), out / "rq3_scatter.png")


if __name__ == "__main__":
    main()
