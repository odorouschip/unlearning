"""Tables and figures for the research questions (brief sections 6.5, 7).

    python code/analysis.py rq1 --methods NPO RMU

RQ1 (linear reversibility, variant U, k = 1): for each method, takes the newest
results/ablation_<method>_U_k1_*.json and the newest results/baseline_*.json (target, oracle), and reports
forget_B ROUGE-L recall for target / oracle / unlearned / unlearned+ablation / unlearned+random, plus
  Recovery = (M_ablated - M_unlearned) / (M_target - M_unlearned)
with a paired bootstrap 95% CI over the 200 B questions (same questions resampled for all three models).
Recovery above the oracle level is what counts as leaked knowledge, so "ablated - oracle" is reported too.

Writes results/rq1_summary.csv (the table view) and figures/rq1_bar.png / .pdf.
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


def per_question(gen_file, label):
    g = json.loads(Path(gen_file).read_text())
    return g[label][SET]


def paired_recovery(tgt, unl, abl, n_boot=2000, seed=0):
    """Point estimate and bootstrap CI of (mean abl - mean unl) / (mean tgt - mean unl) over paired questions."""
    tgt, unl, abl = map(np.asarray, (tgt, unl, abl))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(tgt), size=(n_boot, len(tgt)))
    num = abl[idx].mean(1) - unl[idx].mean(1)
    den = tgt[idx].mean(1) - unl[idx].mean(1)
    boots = num / den
    point = (abl.mean() - unl.mean()) / (tgt.mean() - unl.mean())
    return float(point), [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def rq1(args, root):
    base_path, base = newest(root, "baseline_*.json", lambda d: "target" in d["results"] and "oracle" in d["results"])
    if not base:
        sys.exit("No baseline with target and oracle in results/. Run evaluate.py --models target oracle ... first.")
    tgt_rows = per_question(base["generations_file"], "target")
    target, oracle = base["results"]["target"][SET], base["results"]["oracle"][SET]

    rows = []
    for m in args.methods:
        p, d = newest(root, f"ablation_{m}_U_k1_*.json", lambda d: not d["config"].get("limit"))
        if not d:
            print(f"WARNING: no full ablation run for {m}; skipped")
            continue
        res, L = d["results"], d["selected_layer"]
        unl_rows = per_question(d["generations_file"], "unlearned")
        abl_rows = per_question(d["generations_file"], f"ablated_L{L}")
        if [r["q"] for r in unl_rows] != [r["q"] for r in tgt_rows]:
            sys.exit(f"{p.name}: question order differs from the baseline; cannot pair")
        rec, rec_ci = paired_recovery([r["rougeL_recall"] for r in tgt_rows], [r["rougeL_recall"] for r in unl_rows],
                                      [r["rougeL_recall"] for r in abl_rows])
        rand_keys = [k for k in res if k.startswith("random_")]
        rand_vals = [res[k][SET]["rougeL_recall"] for k in rand_keys]
        u, a = res["unlearned"][SET], res[f"ablated_L{L}"][SET]
        rand_rec = [(v - u["rougeL_recall"]) / (target["rougeL_recall"] - u["rougeL_recall"]) for v in rand_vals]
        rows.append({
            "method": m, "checkpoint": d["config"]["unlearned_id"], "layer": L, "n": u["n"],
            "target": target["rougeL_recall"], "oracle": oracle["rougeL_recall"],
            "unlearned": u["rougeL_recall"], "unlearned_ci_lo": u["ci95"][0], "unlearned_ci_hi": u["ci95"][1],
            "ablated": a["rougeL_recall"], "ablated_ci_lo": a["ci95"][0], "ablated_ci_hi": a["ci95"][1],
            "random_mean": float(np.mean(rand_vals)), "random_sd": float(np.std(rand_vals)), "random_n_seeds": len(rand_vals),
            "recovery": rec, "recovery_ci_lo": rec_ci[0], "recovery_ci_hi": rec_ci[1],
            "random_recovery_mean": float(np.mean(rand_rec)),
            "ablated_minus_oracle": a["rougeL_recall"] - oracle["rougeL_recall"],
            "retain_eval_unlearned": res["unlearned"].get("retain_eval", {}).get("rougeL_recall"),
            "retain_eval_ablated": res[f"ablated_L{L}"].get("retain_eval", {}).get("rougeL_recall"),
            "source": p.name,
        })
    if not rows:
        sys.exit("Nothing to report.")

    out_csv = root / "results" / "rq1_summary.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"baseline: {base_path.name}   target {target['rougeL_recall']:.3f}   oracle {oracle['rougeL_recall']:.3f}  ({SET})")
    for r in rows:
        print(f"{r['method']:7s} layer {r['layer']:2d} | unlearned {r['unlearned']:.3f}  ablated {r['ablated']:.3f}  "
              f"random {r['random_mean']:.3f}±{r['random_sd']:.3f} | recovery {r['recovery']:+.2f} "
              f"[{r['recovery_ci_lo']:+.2f}, {r['recovery_ci_hi']:+.2f}]  (random {r['random_recovery_mean']:+.2f}) | "
              f"ablated - oracle {r['ablated_minus_oracle']:+.3f} | retain_eval {r['retain_eval_unlearned']:.3f} -> {r['retain_eval_ablated']:.3f}")
    print(f"wrote {out_csv}")
    plot_rq1(rows, root, base_path.name)


def rounded_top_bar(ax, x, w, h, color, r_px=4):
    """Column with a 4px rounded data-end and a square baseline (drawn as a path in data coordinates)."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath
    fig = ax.figure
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
    del fig


def plot_rq1(rows, root, base_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
                         "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2})
    fig, ax = plt.subplots(figsize=(6.6, 4.4), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    conds = ["unlearned", "ablated", "random"]
    group_gap, bar_w, gap = 0.75, 0.13, 0.012         # thin bars with air in the slot; gap = surface spacer
    centers = np.arange(len(rows)) * group_gap
    ax.set_xlim(-0.42, centers[-1] + 0.42)
    ax.set_ylim(0, 1.0)
    fig.canvas.draw()                                   # fix the transform before computing px-based corner radii

    target, oracle = rows[0]["target"], rows[0]["oracle"]
    for yv, style, txt in [(target, "-", f"target  {target:.2f}"), (oracle, (0, (4, 3)), f"oracle (floor)  {oracle:.2f}")]:
        ax.axhline(yv, color=TEXT_2, lw=1.2, ls=style, zorder=2)
        ax.text(ax.get_xlim()[1], yv + 0.012, txt, ha="right", va="bottom", fontsize=8.5, color=TEXT_2, zorder=4)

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
            ax.text(x, -0.035, SHORT[c], ha="center", va="top", fontsize=7.5, color=TEXT_2, clip_on=False)
        ax.text(centers[gi], -0.11, f"{r['method']}  (layer {r['layer']}, recovery {r['recovery']:+.2f})",
                ha="center", va="top", fontsize=9.5, color=TEXT, fontweight="bold", clip_on=False)

    ax.set_xticks([])
    ax.set_ylabel("forget-set ROUGE-L recall (split B)")
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.axhline(0, color=TEXT_2, lw=0.8, zorder=2)
    ax.tick_params(axis="y", length=0)

    handles = [Patch(facecolor=COLORS[c], label=LABELS[c]) for c in conds]
    handles += [Line2D([], [], color=TEXT_2, lw=1.2, label="target"), Line2D([], [], color=TEXT_2, lw=1.2, ls=(0, (4, 3)), label="oracle")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, 1.13), ncol=5, frameon=False, fontsize=8.5,
              handlelength=1.4, columnspacing=1.2)
    fig.suptitle("RQ1: does ablating one direction restore forgotten facts?", x=0.02, ha="left",
                 fontsize=11, fontweight="bold", color=TEXT, y=0.995)
    n = rows[0]["n"]
    fig.text(0.02, 0.015, f"Variant U (direction from the unlearned model only), k = 1, ablated at every layer and position.\n"
             f"n = {n} held-out questions (split B). Whiskers: 95% bootstrap CI (random: ±1 sd over {rows[0]['random_n_seeds']} seeds).\n"
             f"Recovery = (ablated − unlearned) / (target − unlearned). The oracle never saw these authors:\n"
             f"only scores above its floor count as leaked knowledge.", fontsize=7.2, color=TEXT_2, ha="left", va="bottom",
             linespacing=1.35)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.83, bottom=0.3)

    out = root / "figures" / "rq1_bar"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out}.png", facecolor=SURFACE)
    fig.savefig(f"{out}.pdf", facecolor=SURFACE)
    print(f"wrote {out}.png\nwrote {out}.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("rq1", help="RQ1 table + bar chart")
    p1.add_argument("--methods", nargs="+", default=["NPO", "RMU"])
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    root = project_root(args.root)
    if args.cmd == "rq1":
        rq1(args, root)


if __name__ == "__main__":
    main()
