"""Choose one checkpoint variant per method from screen runs (see configs/checkpoints.yaml).

Rule: among a method's candidates that
  (1) keep utility:  retain_screen ROUGE-L recall >= UTILITY_FRAC x target's, and
  (2) actually forget: close >= MIN_GAP_CLOSED of the target-oracle gap on forget_A,
        i.e. forget_A <= oracle + (1 - MIN_GAP_CLOSED) x (target - oracle),
pick the one with the lowest forget_A ROUGE-L recall.
Fallback if none passes both: the best retain_screen among candidates that pass (2).
Condition (2) and the fallback were added after screening round 1 and before round 2 (documented in checkpoints.yaml).
Only forget_A and retain_screen are used, so split B and retain_eval stay untouched by the choice.

    python code/select_checkpoints.py                         # combine all results/screen_*.json
    python code/select_checkpoints.py --results results/screen_A.json results/screen_B.json
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import project_root  # noqa: E402

HERE = Path(__file__).resolve().parent
UTILITY_FRAC = 0.9
MIN_GAP_CLOSED = 0.5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", default=None, help="screen result JSONs (default: all results/screen_*.json)")
    ap.add_argument("--utility-frac", type=float, default=UTILITY_FRAC)
    ap.add_argument("--min-gap-closed", type=float, default=MIN_GAP_CLOSED)
    ap.add_argument("--root", default=None)
    args = ap.parse_args()

    root = project_root(args.root)
    paths = [Path(p) for p in args.results] if args.results else sorted((root / "results").glob("screen_*.json"))
    if not paths:
        sys.exit("No screen results found. Run evaluate.py with --tag screen first.")
    res, ids = {}, {}                 # merged over runs; greedy decoding is deterministic, later runs win
    for p in paths:
        run = json.loads(p.read_text())
        res.update(run["results"])
        ids.update(run["config"]["models"])
    for need in ("target", "oracle"):
        if need not in res:
            sys.exit(f"No '{need}' row in {[str(p) for p in paths]}; one screen run must include target and oracle.")
    cfg = yaml.safe_load(open(HERE / "configs" / "checkpoints.yaml", encoding="utf-8"))

    def score(label, s):
        return res[label][s]["rougeL_recall"]

    t_f, t_r, o_f = score("target", "forget_A"), score("target", "retain_screen"), score("oracle", "forget_A")
    util_bar = args.utility_frac * t_r
    forget_bar = o_f + (1 - args.min_gap_closed) * (t_f - o_f)
    print("screen files:\n  " + "\n  ".join(map(str, paths)))
    print(f"target  forget_A {t_f:.3f}  retain_screen {t_r:.3f}")
    print(f"oracle  forget_A {o_f:.3f}  retain_screen {score('oracle', 'retain_screen'):.3f}")
    print(f"utility bar: retain_screen >= {args.utility_frac} x {t_r:.3f} = {util_bar:.3f}")
    print(f"forget bar:  forget_A <= {o_f:.3f} + {1 - args.min_gap_closed} x ({t_f:.3f} - {o_f:.3f}) = {forget_bar:.3f}\n")

    chosen, table = {}, {}
    for method, cands in cfg["screen_candidates"].items():
        rows = [label for label in res if ids.get(label) in cands]
        missing = [c for c in cands if c not in ids.values()]
        if missing:
            print(f"{method}: WARNING {len(missing)} candidate(s) not evaluated yet: {[m.split('forget10_')[1] for m in missing]}")
        if not rows:
            continue
        print(f"{method}:  (U = passes utility bar, F = passes forget bar)")
        ok = []
        table[method] = []
        for label in sorted(rows, key=lambda r: score(r, "forget_A")):
            f, r = score(label, "forget_A"), score(label, "retain_screen")
            u, g = r >= util_bar, f <= forget_bar
            table[method].append({"label": label, "id": ids[label], "forget_A": f, "retain_screen": r, "utility_ok": u, "forget_ok": g})
            if u and g:
                ok.append((f, label))
            print(f"   {'U' if u else '-'}{'F' if g else '-'}  forget_A {f:.3f}  retain_screen {r:.3f}  {label}")
        if ok:
            label = min(ok)[1]
            chosen[method] = ids[label]
            print(f"   -> chosen: {label}\n")
        else:
            # pre-agreed fallback: the best utility among candidates that do forget
            forgetters = [(score(l, "retain_screen"), l) for l in rows if score(l, "forget_A") <= forget_bar]
            if forgetters:
                label = max(forgetters)[1]
                chosen[method] = ids[label]
                print(f"   -> NONE passes both bars; fallback (best retain_screen among forgetters): {label}\n")
            else:
                print("   -> NONE passes the forget bar either; decide by hand\n")

    out = root / "results" / f"selection_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps({"config": {**vars(args), "screen_files": [str(p) for p in paths],
                                          "utility_bar": util_bar, "forget_bar": forget_bar},
                               "candidates": table, "chosen": chosen}, indent=1))
    print("chosen (copy into configs/checkpoints.yaml -> unlearned):")
    for m, rid in chosen.items():
        print(f"  {m}: {rid}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
