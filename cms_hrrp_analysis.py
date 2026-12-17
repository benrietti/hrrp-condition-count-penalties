"""Which hospitals have more readmissions than expected? A CMS HRRP analysis.

Uses only free public CMS Provider Data:
  * Hospital Readmissions Reduction Program (HRRP), dataset 9n3s-kdb3
    https://data.cms.gov/provider-data/dataset/9n3s-kdb3
  * Hospital General Information (optional), dataset xubh-q36u
    https://data.cms.gov/provider-data/dataset/xubh-q36u

Unit of analysis is the hospital (CMS Certification Number). The modeled
outcome is whether a hospital's average excess readmission ratio (ERR) across
its scored measures is above 1.0. "ERR > 1 on any measure" is also reported,
but it is not modeled: hospitals that report more measures get more chances
to exceed 1.0, so that outcome mostly tracks measure count. ERR > 1 is a proxy
for penalty exposure only: the actual HRRP payment adjustment also depends on
dual-eligible peer-group medians.

Usage:
  python cms_hrrp_analysis.py --hrrp FY_2026_HRRP_Hospital.csv \
      [--general Hospital_General_Information.csv] --output results/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = [
    "Number of Discharges", "Excess Readmission Ratio", "Predicted Readmission Rate",
    "Expected Readmission Rate", "Number of Readmissions",
]
MEASURE_LABELS = {
    "READM-30-AMI-HRRP": "Heart attack",
    "READM-30-HF-HRRP": "Heart failure",
    "READM-30-PN-HRRP": "Pneumonia",
    "READM-30-COPD-HRRP": "COPD",
    "READM-30-HIP-KNEE-HRRP": "Hip/knee replacement",
    "READM-30-CABG-HRRP": "CABG surgery",
}
# Column names in Hospital General Information that are used if present.
GENERAL_COLS = {
    "Facility ID": "facility_id",
    "Hospital Type": "hospital_type",
    "Hospital Ownership": "ownership",
    "Emergency Services": "emergency_services",
    "Hospital overall rating": "star_rating",
}
REGIONS = {  # U.S. Census regions
    "Northeast": "CT ME MA NH RI VT NJ NY PA",
    "Midwest": "IL IN MI OH WI IA KS MN MO NE ND SD",
    "South": "DE DC FL GA MD NC SC VA WV AL KY MS TN AR LA OK TX",
    "West": "AZ CO ID MT NV NM UT WY AK CA HI OR WA",
}
STATE_REGION = {s: r for r, states in REGIONS.items() for s in states.split()}


def read_table(path: Path, **kw) -> pd.DataFrame:
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path, **kw)
    return pd.read_csv(path, **kw)


def load_hrrp(path: Path) -> pd.DataFrame:
    df = read_table(path, dtype={"Facility ID": str})
    df["Facility ID"] = df["Facility ID"].str.zfill(6)
    for col in NUMERIC:
        # CMS uses "N/A" and "Too Few to Report" for suppressed values.
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["measure"] = df["Measure Name"].map(MEASURE_LABELS).fillna(df["Measure Name"])
    return df


def hospital_frame(hrrp: pd.DataFrame, general: pd.DataFrame | None) -> pd.DataFrame:
    scored = hrrp.dropna(subset=["Excess Readmission Ratio"])
    hosp = scored.groupby("Facility ID").agg(
        facility_name=("Facility Name", "first"),
        state=("State", "first"),
        measures_reported=("Excess Readmission Ratio", "size"),
        mean_err=("Excess Readmission Ratio", "mean"),
        max_err=("Excess Readmission Ratio", "max"),
        total_discharges=("Number of Discharges", "sum"),
    ).reset_index().rename(columns={"Facility ID": "facility_id"})
    hosp["any_err_above_1"] = (hosp["max_err"] > 1).astype(int)
    hosp["mean_err_above_1"] = (hosp["mean_err"] > 1).astype(int)
    hosp["region"] = hosp["state"].map(STATE_REGION).fillna("Territory/other")
    hosp["log_discharges"] = np.log1p(hosp["total_discharges"].fillna(0))
    if general is not None:
        keep = {k: v for k, v in GENERAL_COLS.items() if k in general.columns}
        g = general[list(keep)].rename(columns=keep)
        g["facility_id"] = g["facility_id"].astype(str).str.zfill(6)
        if "ownership" in g:
            own = g["ownership"].fillna("")
            g["ownership_detail"] = own
            g["ownership"] = np.select(
                [own.str.startswith("Voluntary non-profit"), own.eq("Proprietary"),
                 own.str.startswith("Government") | own.isin(["Veterans Health Administration",
                                                              "Department of Defense", "Tribal"])],
                ["Non-profit", "For-profit", "Government"], default="Physician/other")
        if "star_rating" in g:
            g["star_rating"] = pd.to_numeric(g["star_rating"], errors="coerce")
            g["star_rating"] = g["star_rating"].map(lambda v: "Not rated" if pd.isna(v) else f"{int(v)} star")
        hosp = hosp.merge(g, on="facility_id", how="left", validate="one_to_one")
        hosp["matched_general_info"] = hosp["facility_id"].isin(g["facility_id"]).astype(int)
    return hosp


def fit_model(hosp: pd.DataFrame, seed: int = 42, n_boot: int = 200) -> dict:
    # Star rating is left out on purpose: CMS's overall rating already includes
    # readmission measures, so it would predict the outcome circularly.
    data = hosp[hosp["matched_general_info"] == 1].copy() if "matched_general_info" in hosp else hosp.copy()
    categorical = [c for c in ("region", "hospital_type", "ownership", "emergency_services")
                   if c in data and data[c].nunique(dropna=False) > 1]
    numeric = ["log_discharges", "measures_reported"]
    for c in categorical:
        data[c] = data[c].fillna("Unknown").astype(str)
    X, y = data[categorical + numeric], data["mean_err_above_1"]

    def pipeline():
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), categorical),
            ("num", StandardScaler(), numeric)])
        return Pipeline([("pre", pre), ("model", LogisticRegression(max_iter=2000))])

    folds = min(5, int(y.value_counts().min()))
    cv_auc = cross_val_score(pipeline(), X, y, cv=StratifiedKFold(folds, shuffle=True, random_state=seed),
                             scoring="roc_auc") if folds >= 2 else np.array([np.nan])
    full = pipeline().fit(X, y)
    names = full.named_steps["pre"].get_feature_names_out()
    coefs = full.named_steps["model"].coef_[0]

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(X), len(X))
        if y.iloc[idx].nunique() < 2:
            continue
        b = pipeline().fit(X.iloc[idx], y.iloc[idx])
        bn = list(b.named_steps["pre"].get_feature_names_out())
        bc = dict(zip(bn, b.named_steps["model"].coef_[0]))
        boots.append([bc.get(n, np.nan) for n in names])
    boots = np.array(boots)
    rows = []
    for i, n in enumerate(names):
        lo, hi = np.nanpercentile(boots[:, i], [2.5, 97.5]) if len(boots) else (np.nan, np.nan)
        rows.append(dict(term=n.replace("cat__", "").replace("num__", ""), odds_ratio=float(np.exp(coefs[i])),
                         ci_low=float(np.exp(lo)), ci_high=float(np.exp(hi))))
    return dict(n_hospitals=int(len(X)), outcome_rate=float(y.mean()), cv_roc_auc_mean=float(np.nanmean(cv_auc)),
                cv_roc_auc_sd=float(np.nanstd(cv_auc)), bootstrap_reps=int(len(boots)),
                reference_note="Odds ratios for categories are relative to the dropped first level; "
                               "numeric terms are per 1 SD.", terms=rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hrrp", type=Path, required=True)
    ap.add_argument("--general", type=Path)
    ap.add_argument("--output", type=Path, default=Path("results"))
    ap.add_argument("--bootstrap", type=int, default=200)
    args = ap.parse_args(argv)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    hrrp = load_hrrp(args.hrrp)
    general = read_table(args.general, dtype=str) if args.general else None
    hosp = hospital_frame(hrrp, general)

    measures = hrrp.dropna(subset=["Excess Readmission Ratio"]).groupby("measure").agg(
        hospitals=("Facility ID", "nunique"),
        median_err=("Excess Readmission Ratio", "median"),
        share_err_above_1=("Excess Readmission Ratio", lambda s: (s > 1).mean()),
        median_predicted_rate=("Predicted Readmission Rate", "median"),
    ).reset_index().sort_values("share_err_above_1", ascending=False)
    by_group = {}
    for col in ("region", "ownership", "hospital_type", "star_rating"):
        if col in hosp:
            by_group[col] = (hosp.groupby(col, dropna=False)
                             .agg(hospitals=("facility_id", "size"),
                                  share_mean_err_above_1=("mean_err_above_1", "mean"),
                                  share_any_err_above_1=("any_err_above_1", "mean"),
                                  median_mean_err=("mean_err", "median"))
                             .reset_index().sort_values("hospitals", ascending=False))
    model = fit_model(hosp, n_boot=args.bootstrap)

    hosp.to_csv(out / "hospital_summary.csv", index=False)
    measures.to_csv(out / "measure_summary.csv", index=False)
    for col, frame in by_group.items():
        frame.to_csv(out / f"by_{col}.csv", index=False)
    (out / "model.json").write_text(json.dumps(model, indent=2))

    fmt = lambda v: pd.to_datetime(v).strftime("%b %d, %Y")
    period = f"{fmt(hrrp['Start Date'].dropna().iloc[0])} to {fmt(hrrp['End Date'].dropna().iloc[0])}"
    lines = [
        "# CMS HRRP analysis results", "",
        f"Performance period: {period}. Rows in file: {len(hrrp):,}. "
        f"Hospitals with at least one scored measure: {len(hosp):,}.", "",
        f"Hospitals with average ERR above 1.0: {hosp['mean_err_above_1'].mean():.1%}. "
        f"With ERR above 1.0 on at least one measure: {hosp['any_err_above_1'].mean():.1%} "
        "(not modeled; it rises with the number of measures reported).", "",
        "## By measure", "", measures.to_markdown(index=False, floatfmt=".3f"), "",
    ]
    for col, frame in by_group.items():
        lines += [f"## By {col.replace('_', ' ')}", "", frame.to_markdown(index=False, floatfmt=".3f"), ""]
    lines += ["## Logistic model: average ERR > 1", "",
              f"Cross-validated ROC AUC {model['cv_roc_auc_mean']:.3f} (SD {model['cv_roc_auc_sd']:.3f}). "
              f"{model['reference_note']} 95% intervals from {model['bootstrap_reps']} bootstrap resamples.", "",
              pd.DataFrame(model["terms"]).to_markdown(index=False, floatfmt=".2f"), "",
              "Star rating is shown descriptively but excluded from the model, because CMS's overall "
              "star rating already includes readmission measures.", "",
              "ERR > 1 approximates penalty exposure; the actual HRRP adjustment also uses "
              "dual-eligible peer-group medians."]
    (out / "report.md").write_text("\n".join(lines))
    print(f"Wrote results for {len(hosp):,} hospitals to {out}/")


if __name__ == "__main__":
    main()
