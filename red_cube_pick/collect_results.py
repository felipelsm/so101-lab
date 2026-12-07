# collect_results.py
# Turns the experiment logs into report-ready tables (Markdown) and figures (PNG):
#   * success rate per condition with 95% Wilson intervals  (pick / handover trials)
#   * tracker comparison: MOTA and IDF1 per tracker          (evaluate.py / ablate.py --csv)
#
#   python red_cube_pick/collect_results.py --out report_results \
#       --trials "sim pick YOLO=trials_yolo.jsonl" "sim pick HSV=trials_hsv.jsonl" \
#                "real pick=trials_pick.jsonl" "real handover=trials_handover.jsonl" \
#       --tracking "sim clips=results/sim_eval.csv" "MOT17 (2nd half)=results/mot17_eval.csv"
#
# Trial files: lines written by real_trials.py, sim_trials.py --out, or sim_handover.py.
# A row counts as a success if it really worked ('truth' for real trials, 'gt_lifted' in sim),
# not what the robot believed.
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"      # categorical slots 1 and 2 (validated pair)
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def load_trials(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    ok = [bool(r.get("truth", r.get("gt_lifted", False))) for r in rows]
    believed = [bool(r.get("believed", r.get("success", False))) for r in rows]
    secs = [r.get("seconds", r.get("sim_time_s")) for r, o in zip(rows, ok) if o]
    secs = sorted(s for s in secs if s is not None)
    return dict(n=len(rows), k=sum(ok), agree=sum(a == b for a, b in zip(ok, believed)),
                median_s=secs[len(secs) // 2] if secs else float("nan"))


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def trials_figure(stats, path):
    names = list(stats)
    rates = [stats[n]["k"] / max(stats[n]["n"], 1) * 100 for n in names]
    los = [r - wilson(stats[n]["k"], stats[n]["n"])[0] * 100 for n, r in zip(names, rates)]
    his = [wilson(stats[n]["k"], stats[n]["n"])[1] * 100 - r for n, r in zip(names, rates)]
    fig, ax = plt.subplots(figsize=(max(4, 1.3 * len(names) + 1.5), 3.4), dpi=200)
    x = range(len(names))
    ax.bar(x, rates, width=0.55, color=BLUE, edgecolor="white", linewidth=2)
    ax.errorbar(x, rates, yerr=[los, his], fmt="none", ecolor=INK2, elinewidth=1.2, capsize=4)
    for i, n in enumerate(names):
        ax.text(i, 3, f"{stats[n]['k']}/{stats[n]['n']}", ha="center", va="bottom", color="white",
                fontsize=9, fontweight="bold")
    ax.set_xticks(list(x), names, rotation=15 if len(names) > 3 else 0, ha="right" if len(names) > 3 else "center")
    ax.set_ylim(0, 105)
    ax.set_ylabel("successful picks (%)", color=INK2, fontsize=9)
    ax.set_title("Pick success with 95% Wilson intervals", color=INK, fontsize=11, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def tracking_figure(df, path, title):
    names = list(df.index)
    fig, ax = plt.subplots(figsize=(max(4.5, 1.2 * len(names) + 2), 3.4), dpi=200)
    w = 0.36
    xs = range(len(names))
    for j, (col, label, colr) in enumerate([("mota", "MOTA", BLUE), ("idf1", "IDF1", ORANGE)]):
        vals = df[col].astype(float) * 100
        ax.bar([x + (j - 0.5) * w for x in xs], vals, width=w, color=colr, label=label,
               edgecolor="white", linewidth=2)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(list(xs), names, rotation=20, ha="right")
    ax.set_ylabel("%", color=INK2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", nargs="*", default=[], help='"label=file.jsonl"')
    ap.add_argument("--tracking", nargs="*", default=[], help='"label=evaluate.csv"')
    ap.add_argument("--out", default="report_results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    md = ["# Results\n"]

    if a.trials:
        stats = {}
        for item in a.trials:
            label, f = item.split("=", 1)
            stats[label] = load_trials(f)
        md += ["## Picks\n", "| condition | success | 95% Wilson | gripper check right | median time of a success |",
               "|---|---|---|---|---|"]
        for n, s in stats.items():
            lo, hi = wilson(s["k"], s["n"])
            md.append(f"| {n} | {s['k']}/{s['n']} ({s['k'] / max(s['n'], 1):.0%}) | {lo:.0%} - {hi:.0%} | "
                      f"{s['agree']}/{s['n']} | {s['median_s']:.1f} s |")
        trials_figure(stats, out / "picks.png")
        md.append("\n![picks](picks.png)\n")

    for item in a.tracking:
        label, f = item.split("=", 1)
        df = pd.read_csv(f, index_col=0)
        cols = ["mota", "idf1", "num_switches", "num_fragmentations", "num_false_positives",
                "num_misses", "precision", "recall"]
        md += [f"## Tracking: {label}\n", "| tracker | MOTA | IDF1 | IDs | Frag | FP | FN | Prec | Rec |",
               "|---|---|---|---|---|---|---|---|---|"]
        for name, r in df.iterrows():
            md.append(f"| {name} | {100 * r['mota']:.1f} | {100 * r['idf1']:.1f} | {int(r['num_switches'])} | "
                      f"{int(r['num_fragmentations'])} | {int(r['num_false_positives'])} | {int(r['num_misses'])} | "
                      f"{100 * r['precision']:.1f} | {100 * r['recall']:.1f} |")
        fname = "tracking_" + "".join(c if c.isalnum() else "_" for c in label) + ".png"
        tracking_figure(df[cols], out / fname, f"Tracking: {label}")
        md.append(f"\n![{label}]({fname})\n")

    (out / "results.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out / 'results.md'} and figures in {out}")


if __name__ == "__main__":
    main()
