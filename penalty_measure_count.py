"""Measure count and actual HRRP penalties, using CMS's exact peer-group rule.

Input: the FY2026 IPPS final rule HRRP Supplemental Data File
  https://www.cms.gov/files/zip/fy2026-hospital-readmissions-reduction-program-supplemental-data-file.zip
(the tab-delimited "FR FY 2026.txt" inside the zip, or the .xlsx sheet "FR FY 2026").

A condition counts toward a hospital's penalty when it has 25+ eligible
discharges and its ERR exceeds its dual-eligible peer group's median ERR
(CMS's "penalty indicator"). A hospital is penalized when its payment
reduction is above 0%, which happens if any one condition counts.

Questions answered:
  1. How does the share penalized rise with the number of eligible conditions?
  2. Does that rise persist for hospitals at or better than their peers overall
     (average ERR minus peer median <= 0 across eligible conditions)?
  3. How much of it is chance? Permutation null: within each condition and
     peer group, shuffle hospitals' excess (ERR - peer median), keeping each
     hospital's set of eligible conditions.
  4. Holding overall performance fixed, does condition count still predict
     penalty? (logistic regression)

Usage:
  python penalty_measure_count.py --supplemental "FR FY 2026.txt" --output results/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

CONDITIONS = ["AMI", "COPD", "HF", "pneumonia", "CABG", "THA/TKA"]
MIN_DISCHARGES = 25


def load_supplemental(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path, sheet_name="FR FY 2026", header=1, dtype=str)
    else:
        df = pd.read_csv(path, sep="\t", header=1, dtype=str, encoding="latin-1")
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df = df[df["Hospital CCN"].str.fullmatch(r"\w{6}", na=False)].copy()
    num = lambda s: pd.to_numeric(s.str.replace("%", "", regex=False).str.strip().replace(".", np.nan), errors="coerce")
    out = pd.DataFrame({
        "ccn": df["Hospital CCN"],
        "payment_reduction_pct": num(df["Payment reduction percentage"]),
        "dual_proportion": num(df["Dual proportion"]),
        "peer_group": num(df["Peer group assignment"]).astype("Int64"),
        "neutrality_modifier": num(df["Neutrality modifier"]),
    })
    for c in CONDITIONS:
        out[f"n_{c}"] = num(df[f"Number of eligible discharges for {c}"])
        out[f"err_{c}"] = num(df[f"ERR for {c}"])
        out[f"med_{c}"] = num(df[f"Peer group median ERR for {c}"])
        out[f"flag_{c}"] = df[f"Penalty indicator for {c}"].str.strip().eq("Y")
        out[f"drg_{c}"] = num(df[f"DRG payment ratio for {c}"])
    return out.reset_index(drop=True)


def derive(df: pd.DataFrame):
    elig = pd.DataFrame({c: (df[f"n_{c}"] >= MIN_DISCHARGES) & df[f"err_{c}"].notna() & df[f"med_{c}"].notna()
                         for c in CONDITIONS})
    excess = pd.DataFrame({c: df[f"err_{c}"] - df[f"med_{c}"] for c in CONDITIONS}).where(elig)
    df = df.copy()
    df["eligible_conditions"] = elig.sum(axis=1)
    df["penalized"] = (df["payment_reduction_pct"] > 0).astype(int)
    df["any_flag"] = pd.DataFrame({c: df[f"flag_{c}"] for c in CONDITIONS}).any(axis=1).astype(int)
    df["mean_excess"] = excess.mean(axis=1)
    df["avg_or_better"] = (df["mean_excess"] <= 0).astype(int)
    return df[df["eligible_conditions"] > 0].copy(), excess.loc[df["eligible_conditions"] > 0]


def by_count(flagged: pd.Series, k: pd.Series) -> pd.Series:
    return flagged.groupby(k).mean()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--supplemental", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path("results"))
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    df, excess = derive(load_supplemental(args.supplemental))
    k = df["eligible_conditions"]
    agree = float((df["penalized"] == df["any_flag"]).mean())

    observed = by_count(df["penalized"], k)
    ok = df["avg_or_better"] == 1
    observed_ok = by_count(df.loc[ok, "penalized"], k[ok])
    reduction_ok = df.loc[ok].groupby("eligible_conditions")["payment_reduction_pct"].mean()

    # Permutation null within condition x peer group.
    groups = df["peer_group"].values
    sims = []
    for _ in range(args.reps):
        shuffled = excess.copy()
        for c in CONDITIONS:
            col = excess[c].values.copy()
            for g in np.unique(groups[~pd.isna(groups)]):
                idx = np.where((groups == g) & ~np.isnan(col))[0]
                col[idx] = rng.permutation(col[idx])
            shuffled[c] = col
        sims.append(by_count((shuffled > 0).any(axis=1).astype(int), k))
    sims = pd.concat(sims, axis=1)

    counts = k.value_counts().sort_index()
    rows = []
    for kk in counts.index:
        rows.append(dict(
            threshold="peer", conditions_reported=int(kk), hospitals=int(counts[kk]),
            observed_flagged=float(observed[kk]),
            flagged_among_avg_at_or_below=float(observed_ok.get(kk, np.nan)),
            hospitals_avg_at_or_below=int((k[ok] == kk).sum()),
            mean_reduction_pct_avg_or_better=float(reduction_ok.get(kk, np.nan)),
            permutation_null_mean=float(sims.loc[kk].mean()),
            permutation_null_low=float(sims.loc[kk].quantile(0.025)),
            permutation_null_high=float(sims.loc[kk].quantile(0.975)),
        ))
    table = pd.DataFrame(rows)

    def odds_ratio_per_condition(columns):
        """Odds ratio per additional eligible condition with a 300-resample bootstrap CI."""
        X = df[columns].dropna()
        y = df.loc[X.index, "penalized"]
        model = LogisticRegression(max_iter=3000).fit(StandardScaler().fit_transform(X), y)
        point = float(np.exp(model.coef_[0][0] / X["eligible_conditions"].std()))
        boots = []
        for _ in range(300):
            i = rng.integers(0, len(X), len(X))
            Xi, yi = X.iloc[i], y.iloc[i]
            b = LogisticRegression(max_iter=3000).fit(StandardScaler().fit_transform(Xi), yi)
            boots.append(np.exp(b.coef_[0][0] / Xi["eligible_conditions"].std()))
        return point, boots

    # Main model: penalty ~ condition count + overall performance + dual proportion.
    or_per_condition, boots = odds_ratio_per_condition(["eligible_conditions", "mean_excess", "dual_proportion"])
    # Sensitivity: also adjust for hospital size (log total eligible discharges), which is
    # strongly correlated with the number of eligible conditions.
    eligible_n = pd.DataFrame({c: df[f"n_{c}"].where(df[f"n_{c}"] >= MIN_DISCHARGES) for c in CONDITIONS})
    df["log_eligible_discharges"] = np.log(eligible_n.sum(axis=1))
    size_corr = float(np.corrcoef(df["eligible_conditions"], df["log_eligible_discharges"])[0, 1])
    or_size_adj, boots_size = odds_ratio_per_condition(
        ["eligible_conditions", "mean_excess", "dual_proportion", "log_eligible_discharges"])

    summary = dict(
        hospitals=int(len(df)), penalized_share=float(df["penalized"].mean()),
        penalty_rule_check_agreement=agree,
        per_condition_flag_share={c: float(df.loc[excess[c].notna(), f"flag_{c}"].mean()) for c in CONDITIONS},
        avg_or_better_hospitals=int(ok.sum()), avg_or_better_penalized_share=float(df.loc[ok, "penalized"].mean()),
        avg_or_better_mean_reduction_pct=float(df.loc[ok, "payment_reduction_pct"].mean()),
        odds_ratio_per_additional_condition=or_per_condition,
        odds_ratio_ci=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        model_note="Logistic regression of penalized on eligible condition count, mean excess "
                   "(ERR minus peer median, averaged over eligible conditions) and dual proportion; "
                   "odds ratio per one additional eligible condition, 300 bootstrap resamples.",
        size_adjusted_odds_ratio=or_size_adj,
        size_adjusted_odds_ratio_ci=[float(np.percentile(boots_size, 2.5)), float(np.percentile(boots_size, 97.5))],
        condition_count_size_correlation=size_corr,
        reps=args.reps,
    )
    table.to_csv(args.output / "penalty_measure_count.csv", index=False)
    df.drop(columns=[c for c in df.columns if c.startswith(("flag_", "drg_"))]).to_csv(
        args.output / "penalty_hospitals.csv", index=False)
    (args.output / "penalty_measure_count.json").write_text(json.dumps(summary, indent=2))

    view = table.drop(columns="threshold").copy()
    for c in ("observed_flagged", "flagged_among_avg_at_or_below", "permutation_null_mean",
              "permutation_null_low", "permutation_null_high"):
        view[c] = (view[c] * 100).round(1)
    view["mean_reduction_pct_avg_or_better"] = view["mean_reduction_pct_avg_or_better"].round(3)
    lines = [
        "# Condition count and actual FY2026 HRRP penalties", "",
        f"{len(df):,} hospitals with at least one eligible condition (25+ discharges). "
        f"{summary['penalized_share']:.1%} received a payment reduction. "
        f"Penalty flag check against CMS's payment reduction: {agree:.1%} agreement.", "",
        f"Hospitals at or better than their peers on average: {ok.sum():,}. "
        f"Of these, {summary['avg_or_better_penalized_share']:.1%} were still penalized "
        f"(mean reduction {summary['avg_or_better_mean_reduction_pct']:.3f}% of base payments).", "",
        f"Odds ratio per additional eligible condition, holding overall performance and dual proportion fixed: "
        f"{or_per_condition:.2f} (95% CI {summary['odds_ratio_ci'][0]:.2f}–{summary['odds_ratio_ci'][1]:.2f}).", "",
        f"Sensitivity, also adjusting for log total eligible discharges (correlation with condition count "
        f"r = {size_corr:.2f}): {or_size_adj:.2f} (95% CI {summary['size_adjusted_odds_ratio_ci'][0]:.2f}–"
        f"{summary['size_adjusted_odds_ratio_ci'][1]:.2f}).", "",
        "Percent penalized by number of eligible conditions (permutation null: "
        f"{args.reps:,} shuffles within condition and peer group):", "",
        view.to_markdown(index=False), "",
    ]
    (args.output / "penalty_measure_count.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
