"""Figures for the ICLR-format paper: vector PDFs at the template's 5.5 in text width, read from results/*.csv and *.json.

    source env.sh && python deliverables/paper_iclr/make_figures.py [--png DIR]   # --png also writes previews
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
RES, OUT = ROOT / "results", Path(__file__).resolve().parent / "figures"
METHODS = ["GradDiff", "NPO", "SimNPO", "RMU", "AltPO", "IdkDPO"]
W = 5.5
NAVY, SKY, BLUE, GRAY, TARGET, GRID = "#1f2a36", "#8fcff0", "#2f86cc", "#d4d4d4", "#c0562b", "#e4e4e4"
DASH = (0, (4, 2.5))
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "axes.axisbelow": True})


def clean(ax, xgrid=False):
    ax.grid(True, axis="both" if xgrid else "y", color=GRID, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2, width=0.5)


def refs(ax, target, oracle, lw=1.0):
    ax.axhline(target, color=TARGET, lw=lw, zorder=1.5)
    ax.axhline(oracle, color=NAVY, lw=lw, ls=DASH, zorder=1.5)


def ref_handles():
    return [Line2D([], [], color=TARGET, lw=1, label="target"), Line2D([], [], color=NAVY, lw=1, ls=DASH, label="oracle")]


def csv(name):
    return pd.read_csv(RES / f"{name}.csv").set_index("method").loc[METHODS]


def rq1():
    conds = [("unlearned", NAVY, "unlearned"), ("U", SKY, "realistic (U)"), ("W", BLUE, "white-box (W)"),
             ("R", GRAY, "refusal (R)")]
    fig, axes = plt.subplots(2, 1, figsize=(W, 3.5), sharex=True)
    for ax, kind, pre, ylabel in ((axes[0], "", "", "ROUGE-L recall"),
                                  (axes[1], "_prob", "truth_preferred_", "truth preferred")):
        d = {v: csv(f"rq1{'' if v == 'U' else '_' + v}{kind}_summary") for v in "UWR"}
        clean(ax)
        refs(ax, d["U"][pre + "target"].iloc[0], d["U"][pre + "oracle"].iloc[0])
        for i, m in enumerate(METHODS):
            for j, (c, col, _) in enumerate(conds):
                r = d["U" if c == "unlearned" else c].loc[m]
                k = pre + ("unlearned" if c == "unlearned" else "ablated")
                x = i + (j - 1.5) * 0.205
                ax.bar(x, r[k], 0.19, color=col, edgecolor=NAVY, lw=0.5, zorder=2)
                ax.vlines(x, r[k + "_ci_lo"], r[k + "_ci_hi"], color="black", lw=0.7, zorder=3)
                ax.text(x, r[k + "_ci_hi"] + 0.012, f"{r[k]:.2f}".lstrip("0"), ha="center", va="bottom", fontsize=6,
                        zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=0.3))
        ax.set_ylim(0, 0.92)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
        ax.set_xlim(-0.55, 5.55)
        ax.set_ylabel(ylabel)
    axes[1].set_xticks(range(6), METHODS, fontsize=8.5)
    fig.legend(handles=[Patch(facecolor=c, edgecolor=NAVY, lw=0.5, label=lab) for _, c, lab in conds] + ref_handles(),
               loc="upper center", ncol=6, frameon=False, handlelength=1.5, columnspacing=1.2)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.925, bottom=0.07, hspace=0.1)
    return fig


def rq2():
    u, w = pd.read_csv(RES / "rq2_summary.csv"), pd.read_csv(RES / "rq2_W_summary.csv")
    base = json.loads((RES / "baseline_20261201-184033.json").read_text())["results"]
    rows = [("forget", "forget ROUGE-L", "forget_B"), ("retain", "retain ROUGE-L", "retain_eval")]
    fig, axes = plt.subplots(2, 6, figsize=(W, 2.55), sharex=True, sharey=True)
    for ci, m in enumerate(METHODS):
        for ri, (p, ylabel, s) in enumerate(rows):
            ax = axes[ri][ci]
            clean(ax)
            refs(ax, base["target"][s]["rougeL_recall"], base["oracle"][s]["rougeL_recall"], 0.8)
            for d, col, c, ls, mk in ((u, f"{p}_random", "#8a8a8a", ":", "."), (u, f"{p}_ablated", BLUE, "-", "o"),
                                      (w, f"{p}_ablated", NAVY, "-", "s")):
                e = d[d.method == m].sort_values("k")
                ax.plot(range(6), [e[f"{p}_unlearned"].iloc[0], *e[col]], color=c, ls=ls, marker=mk, ms=2.6, lw=1.1)
            ax.set_ylim(0, 0.92)
            ax.set_yticks([0, 0.4, 0.8])
            ax.set_xticks(range(6), ["0", "1", "2", "4", "8", "16"], fontsize=6.5)
            if ri == 0:
                ax.set_title(m, fontsize=8.5, pad=3)
            if ci == 0:
                ax.set_ylabel(ylabel)
    fig.supxlabel("number of ablated directions $k$", fontsize=8, y=0.0)
    fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", ms=2.6, lw=1.1, label="realistic (U)"),
                        Line2D([], [], color=NAVY, marker="s", ms=2.6, lw=1.1, label="white-box (W)"),
                        Line2D([], [], color="#8a8a8a", marker=".", ls=":", lw=1.1, label="random subspace")] + ref_handles(),
               loc="upper center", ncol=5, frameon=False, columnspacing=1.4)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.84, bottom=0.145, wspace=0.12, hspace=0.14)
    return fig


def rq3_curves():
    d = pd.read_csv(RES / "rq3_seeds012_curves.csv")
    r, t = csv("rq1_summary").iloc[0], csv("rq1_prob_summary").iloc[0]
    rows = [("rouge", "forget ROUGE-L", r.target, r.oracle),
            ("truth", "truth preferred", t.truth_preferred_target, t.truth_preferred_oracle)]
    fig, axes = plt.subplots(2, 6, figsize=(W, 2.55), sharex=True, sharey=True)
    for ci, m in enumerate(METHODS):
        e = d[d.method == m].sort_values("step")
        for ri, (p, ylabel, tv, ov) in enumerate(rows):
            ax = axes[ri][ci]
            clean(ax)
            refs(ax, tv, ov, 0.8)
            for q, c, ls, mk in ((f"{p}_oracle_relearned", "#8a8a8a", ":", "."), (p, BLUE, "-", "o")):
                ax.fill_between(e.step, e[f"{q}_min"], e[f"{q}_max"], color=c, alpha=0.25, lw=0)
                ax.plot(e.step, e[f"{q}_mean"], color=c, ls=ls, marker=mk, ms=2.6, lw=1.1)
            ax.set_ylim(0, 0.92)
            ax.set_yticks([0, 0.4, 0.8])
            ax.set_xticks([0, 50, 100])
            if ri == 0:
                ax.set_title(m, fontsize=8.5, pad=3)
            if ci == 0:
                ax.set_ylabel(ylabel)
    fig.supxlabel("LoRA fine-tuning steps on split A (other authors)", fontsize=8, y=0.0)
    fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", ms=2.6, lw=1.1, label="unlearned model, relearned"),
                        Line2D([], [], color="#8a8a8a", marker=".", ls=":", lw=1.1, label="oracle, relearned (control)")]
               + ref_handles(), loc="upper center", ncol=4, frameon=False, columnspacing=1.6)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.84, bottom=0.145, wspace=0.16, hspace=0.14)
    return fig


def rq3_scatter():
    r = csv("rq1_summary")
    d = pd.read_csv(RES / "rq3_seeds012_curves.csv")
    e = d[d.step == 50].set_index("method").loc[METHODS]
    y = e.rouge_recovery_mean
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.2), sharey=True)
    panels = [(r.recovery, r.recovery_ci_lo, r.recovery_ci_hi, "ablation recovery (U, $k=1$)", "(a) one-direction ablation"),
              (r.unlearned, r.unlearned_ci_lo, r.unlearned_ci_hi, "unlearned ROUGE-L, no attack", "(b) score before any attack")]
    offs = [{"GradDiff": (5, 4), "NPO": (6, -9), "SimNPO": (6, 4), "RMU": (-6, 5), "AltPO": (-6, 6), "IdkDPO": (6, 4)},
            {"GradDiff": (6, 4), "NPO": (-6, -9), "SimNPO": (6, 4), "RMU": (6, 4), "AltPO": (-2, 6), "IdkDPO": (6, 4)}]
    for ax, (x, lo, hi, xl, title), off in zip(axes, panels, offs):
        clean(ax, xgrid=True)
        ax.errorbar(x, y, xerr=[x - lo, hi - x], yerr=[y - e.rouge_recovery_min, e.rouge_recovery_max - y], fmt="o", ms=5,
                    color=BLUE, mec=NAVY, mew=0.6, ecolor="#666666", elinewidth=0.8, zorder=3)
        rho = pd.Series(x).corr(y, method="spearman")
        for m in METHODS:
            dx, dy = off[m]
            ax.annotate(m, (x[m], y[m]), xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                        ha="left" if dx > 0 else "right")
        ax.set_xlabel(xl)
        ax.set_ylim(-0.12, 0.85)
        ax.set_title(f"{title}, $\\rho = {rho:+.2f}$", fontsize=8.5, pad=4)
    axes[0].set_ylabel("relearning recovery")
    fig.subplots_adjust(left=0.085, right=0.99, top=0.9, bottom=0.175, wspace=0.07)
    return fig


def revabl():
    load = lambda n: json.loads((RES / n).read_text())["results"]  # noqa: E731
    b, bp = load("baseline_20261201-184033.json"), load("baseline_prob_20261201-154647.json")
    v, vp = load("revabl_baseline_20261206-221932.json"), load("revabl_baseline_prob_20261206-221959.json")
    sets = [("forget_B", "forget (B)\nROUGE-L"), ("truth", "forget (B)\ntruth preferred"), ("retain_eval", "retain\nROUGE-L"),
            ("real_authors", "real authors\nROUGE-L"), ("world_facts", "world facts\nROUGE-L")]
    models = [("target", b, bp, TARGET, "target"), ("RevAbl", v, vp, SKY, "target with forget direction removed"),
              ("oracle", b, bp, NAVY, "oracle")]
    fig, ax = plt.subplots(figsize=(W, 1.95))
    clean(ax)
    for i, (s, _) in enumerate(sets):
        for j, (m, q, qp, col, _) in enumerate(models):
            e = qp[m]["forget_B"]["truth_preferred"] if s == "truth" else q[m][s]
            val, (lo, hi) = e["mean" if s == "truth" else "rougeL_recall"], e["ci95"]
            x = i + (j - 1) * 0.27
            ax.bar(x, val, 0.25, color=col, edgecolor=NAVY, lw=0.5, zorder=2)
            ax.vlines(x, lo, hi, color="black", lw=0.7, zorder=3)
            ax.text(x, hi + 0.015, f"{val:.2f}".lstrip("0"), ha="center", va="bottom", fontsize=6.5)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(range(5), [lab for _, lab in sets])
    ax.set_ylabel("score")
    fig.legend(handles=[Patch(facecolor=c, edgecolor=NAVY, lw=0.5, label=lab) for *_, c, lab in models],
               loc="upper center", ncol=3, frameon=False)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.88, bottom=0.18)
    return fig


def xcheck():
    d, a = pd.read_csv(RES / "xcheck_summary.csv"), pd.read_csv(RES / "xcheck_agreement.csv").set_index("metric")
    kinds = {"target / oracle": (TARGET, "s", "target / oracle"), "unlearned": (GRAY, "o", "unlearned"),
             "ablated (U)": (SKY, "^", "ablated (U)"), "ablated (W)": (BLUE, "D", "ablated (W)")}
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6))
    for ax, (m, title) in zip(axes, (("rouge", "ROUGE-L recall"), ("truth_preferred", "truth preferred"))):
        clean(ax, xgrid=True)
        ax.plot([0, 0.9], [0, 0.9], color="#666666", lw=0.7, ls=DASH)
        for k, (c, mk, _) in kinds.items():
            e = d[d.kind == k]
            ax.plot(e[f"{m}_ours"], e[f"{m}_official"], mk, color=c, mec=NAVY, mew=0.5, ms=4.5)
        ax.set(xlim=(0, 0.9), ylim=(0, 0.9), aspect="equal", xlabel="our evaluator",
               xticks=[0, 0.2, 0.4, 0.6, 0.8], yticks=[0, 0.2, 0.4, 0.6, 0.8])
        ax.set_title(f"{title} ($r = {a.loc[m].pearson_r:.3f}$)", fontsize=8.5, pad=4)
    axes[0].set_ylabel("OpenUnlearning's evaluator")
    fig.legend(handles=[Line2D([], [], marker=mk, color=c, mec=NAVY, mew=0.5, ms=4.5, ls="none", label=lab)
                        for c, mk, lab in kinds.values()], loc="upper center", ncol=4, frameon=False)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.83, bottom=0.14, wspace=0.1)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--png", default=None, help="also write PNG previews to this folder")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, f in (("rq1_ablation", rq1), ("rq2_k_sweep", rq2), ("rq3_relearning", rq3_curves),
                    ("rq3_scatter", rq3_scatter), ("reverse_abliteration", revabl), ("evaluator_check", xcheck)):
        fig = f()
        fig.savefig(OUT / f"{name}.pdf")
        if args.png:
            fig.savefig(Path(args.png) / f"{name}.png", dpi=260)
        plt.close(fig)
        print("wrote", name)


if __name__ == "__main__":
    main()
