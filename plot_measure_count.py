"""Figure: share of hospitals flagged on at least one condition, by conditions reported."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", type=Path, required=True, help="measure_count_simulation.csv")
    ap.add_argument("--output", type=Path, default=Path("results/measure_count_figure.png"))
    ap.add_argument("--threshold", default="median", choices=["median", "flat", "peer"])
    args = ap.parse_args(argv)

    t = pd.read_csv(args.table).query("threshold == @args.threshold").sort_values("conditions_reported")
    x = t["conditions_reported"]
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    fig.patch.set_facecolor("white")

    ax.fill_between(x, t.permutation_null_low * 100, t.permutation_null_high * 100, color=AQUA, alpha=0.18, lw=0)
    series = [
        (t.permutation_null_mean, AQUA, "Expected by chance alone"),
        (t.observed_flagged, BLUE, "All hospitals (observed)"),
        (t.flagged_among_avg_at_or_below, ORANGE,
         "At or better than peers overall" if args.threshold == "peer" else "Hospitals average or better overall"),
    ]
    for y, color, label in series:
        vals = y * 100
        # With one condition, "average or better" means "not flagged" by definition.
        xs = x[x >= 2] if color == ORANGE else x
        vals_plot = vals[x >= 2] if color == ORANGE else vals
        ax.plot(xs, vals_plot, color=color, lw=2, marker="o", ms=6, mec="white", mew=1.5, zorder=3)
        ax.annotate(f"{label}  {vals.iloc[-1]:.0f}%", (x.iloc[-1], vals.iloc[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=TEXT)

    ax.set_xlim(0.6, 6.15)
    ax.set_ylim(0, 105)
    ax.set_xticks(range(1, 7))
    peer = args.threshold == "peer"
    ax.set_xlabel("HRRP conditions " + ("eligible (25+ discharges)" if peer else "reported by the hospital"),
                  color=MUTED, fontsize=9)
    ax.set_ylabel("Penalized (%)" if peer else "Flagged on at least one condition (%)", color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    cut = {"median": "the condition median", "flat": "1.0",
           "peer": "its peer-group median"}[args.threshold]
    title = ("More eligible conditions, more hospitals penalized" if peer
             else "More conditions reported, more hospitals flagged")
    first = ("Penalized = payment reduction under CMS's peer-group rule (ERR above peer-group median\n"
             "on any condition with 25+ discharges).\n" if peer
             else f"Flagged = excess readmission ratio above {cut} on any condition.\n")
    fig.text(0.04, 0.955, title, fontsize=12, color=TEXT, fontweight="bold", va="top")
    fig.text(0.04, 0.895, first +
             f"CMS HRRP FY2026 (Jul 2021–Jun 2024), {int(t.hospitals.sum()):,} hospitals. Shaded band: 95% range "
             "of 1,000 permutations\nshuffling ratios across hospitals (chance alone).",
             fontsize=7.5, color=MUTED, va="top", linespacing=1.4)
    fig.subplots_adjust(left=0.1, right=0.62, top=0.71 if peer else 0.75, bottom=0.12)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, facecolor="white")
    print(args.output)


if __name__ == "__main__":
    main()
