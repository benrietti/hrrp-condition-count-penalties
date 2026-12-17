"""Does reporting more HRRP conditions raise a hospital's chance of being flagged?

A hospital is "flagged" if its excess readmission ratio (ERR) exceeds the
threshold on at least one condition, mirroring how any single condition can
trigger an HRRP payment reduction. Thresholds:
  * "flat":   ERR > 1.0
  * "median": ERR > that condition's national median ERR. This approximates
    the peer-group-median rule CMS has used since FY2019; the exact rule needs
    each hospital's dual-eligible peer group from the IPPS HRRP supplemental file.

Compared against two chance-only benchmarks:
  * Independence: 1 - (1 - p)^k, where p is the per-condition share above threshold.
  * Permutation null: within each condition, ERRs are shuffled across hospitals
    that report it, keeping each hospital's set of conditions but breaking any
    link between a hospital's conditions. Repeated --reps times.

Usage:
  python measure_count_simulation.py --hrrp FY_2026_HRRP_Hospital.xlsx --output results/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cms_hrrp_analysis import load_hrrp


def flagged_by_count(wide: pd.DataFrame, thresholds: pd.Series) -> pd.Series:
    above = wide.gt(thresholds, axis=1) & wide.notna()
    k = wide.notna().sum(axis=1)
    return above.any(axis=1).groupby(k).mean()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--hrrp", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path("results"))
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    hrrp = load_hrrp(args.hrrp).dropna(subset=["Excess Readmission Ratio"])
    wide = hrrp.pivot_table(index="Facility ID", columns="measure", values="Excess Readmission Ratio", aggfunc="first")
    k = wide.notna().sum(axis=1)
    counts = k.value_counts().sort_index()

    # Correlation between a hospital's conditions (shows how much is hospital-wide, not chance).
    corr = wide.corr(min_periods=200)
    mean_offdiag = float(corr.where(~np.eye(len(corr), dtype=bool)).stack().mean())

    rows, summary = [], {}
    for name, thr in {"flat": pd.Series(1.0, index=wide.columns), "median": wide.median()}.items():
        p = wide.gt(thr, axis=1).sum() / wide.notna().sum()
        p_bar = float(p.mean())
        observed = flagged_by_count(wide, thr)
        # Hospitals whose average ERR is at or below threshold-level performance.
        avg_ok = wide.sub(thr, axis=1).mean(axis=1) <= 0
        observed_avg_ok = flagged_by_count(wide[avg_ok], thr)

        sims = []
        for _ in range(args.reps):
            shuffled = wide.copy()
            for col in wide.columns:
                mask = wide[col].notna()
                shuffled.loc[mask, col] = rng.permutation(wide.loc[mask, col].values)
            sims.append(flagged_by_count(shuffled, thr))
        sims = pd.concat(sims, axis=1)

        for kk in counts.index:
            rows.append(dict(
                threshold=name, conditions_reported=int(kk), hospitals=int(counts[kk]),
                observed_flagged=float(observed[kk]),
                flagged_among_avg_at_or_below=float(observed_avg_ok.get(kk, np.nan)),
                hospitals_avg_at_or_below=int((k[avg_ok] == kk).sum()),
                independence_expected=float(1 - (1 - p_bar) ** kk),
                permutation_null_mean=float(sims.loc[kk].mean()),
                permutation_null_low=float(sims.loc[kk].quantile(0.025)),
                permutation_null_high=float(sims.loc[kk].quantile(0.975)),
            ))
        summary[name] = dict(per_condition_share_above=p.round(4).to_dict(), mean_share_above=p_bar,
                             overall_flagged=float((wide.gt(thr, axis=1) & wide.notna()).any(axis=1).mean()))

    table = pd.DataFrame(rows)
    table.to_csv(args.output / "measure_count_simulation.csv", index=False)
    summary.update(hospitals=int(len(wide)), reps=args.reps,
                   mean_between_condition_correlation=mean_offdiag,
                   condition_correlations=corr.round(3).to_dict())
    (args.output / "measure_count_simulation.json").write_text(json.dumps(summary, indent=2))

    view = table.copy()
    for c in view.columns:
        if c not in ("threshold", "conditions_reported", "hospitals", "hospitals_avg_at_or_below"):
            view[c] = (view[c] * 100).round(1)
    lines = ["# Measure-count simulation", "",
             f"{len(wide):,} hospitals; {args.reps:,} permutations. Values are percentages of hospitals flagged "
             "(ERR above threshold on at least one condition).", "",
             f"Average correlation between a hospital's conditions: {mean_offdiag:.2f}.", ""]
    for name, label in (("flat", "Threshold ERR > 1.0"), ("median", "Threshold ERR > condition median")):
        lines += [f"## {label}", "", view[view.threshold == name].drop(columns="threshold")
                  .to_markdown(index=False), ""]
    (args.output / "measure_count_simulation.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
