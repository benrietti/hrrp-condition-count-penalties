# HRRP condition count and penalties

Code for the research letter *Number of Eligible Conditions and Penalty Risk in the Hospital Readmissions Reduction Program* (FY2026). Hospitals eligible for more HRRP conditions are more likely to be penalized, independent of overall readmission performance, largely because any single condition above its peer-group median triggers a penalty. All inputs are free public CMS files; no patient-level data are used.

**Main analysis:** `penalty_measure_count.py` (actual FY2026 penalties under CMS's peer-group rule) and `plot_measure_count.py` (figure). Supporting analyses: `cms_hrrp_analysis.py` (hospital characteristics) and `measure_count_simulation.py` (Provider Data version with a median threshold).

Install: `pip install -r requirements.txt`


Which U.S. hospitals have more 30-day readmissions than expected, and what hospital characteristics go with that? Built only on free, public CMS Provider Data, so there's no patient data, no data use agreement and no organizational sign-off.

## Data (download both, CSV or Excel)

1. **Hospital Readmissions Reduction Program – Hospital** (dataset `9n3s-kdb3`)
   https://data.cms.gov/provider-data/dataset/9n3s-kdb3
2. **Hospital General Information** (dataset `xubh-q36u`), for ownership, type and star rating
   https://data.cms.gov/provider-data/dataset/xubh-q36u

Column definitions are in the [CMS Hospital data dictionary](https://data.cms.gov/provider-data/sites/default/files/data_dictionaries/hospital/HOSPITAL_Data_Dictionary.pdf).

## Run

```bash
pip install pandas scikit-learn tabulate
python cms_hrrp_analysis.py \
  --hrrp FY_2026_Hospital_Readmissions_Reduction_Program_Hospital.csv \
  --general Hospital_General_Information.csv \
  --output results/
```

## Outputs (in `results/`)

| File | Contents |
| --- | --- |
| `report.md` | Readable summary of all results |
| `hospital_summary.csv` | One row per hospital: measures reported, mean and max excess readmission ratio (ERR), discharges, attributes |
| `measure_summary.csv` | Per condition: hospitals, median ERR, share with ERR > 1 |
| `by_region.csv`, `by_ownership.csv`, `by_hospital_type.csv`, `by_star_rating.csv` | Group comparisons |
| `model.json` | Logistic model of "average ERR > 1": cross-validated AUC, odds ratios with bootstrap 95% intervals |

## Method notes and limits

- Unit of analysis is the hospital; suppressed values ("N/A", "Too Few to Report") are treated as missing.
- "ERR > 1 on any measure" is reported but not modeled, because it rises mechanically with the number of measures a hospital reports.
- ERR > 1 is a proxy for penalty exposure. The actual HRRP payment adjustment also compares hospitals within dual-eligible peer groups.
- Star rating is compared descriptively but kept out of the model: CMS's overall star rating includes readmission measures, so it would predict the outcome circularly.
- Results are associations across hospitals, not causes.
- ERR is already risk-adjusted by CMS, so hospital-level differences reflect what CMS's adjustment does not capture.

## Measure-count simulation

Tests whether hospitals that report more HRRP conditions are flagged (excess readmission ratio above threshold on at least one condition) more often, compared with what chance alone would produce.

```bash
pip install matplotlib
python measure_count_simulation.py --hrrp FY_2026_Hospital_Readmissions_Reduction_Program_Hospital.xlsx --output results/
python plot_measure_count.py --table results/measure_count_simulation.csv --output results/measure_count_figure.png
```

Outputs: `measure_count_simulation.md` / `.csv` / `.json` and `measure_count_figure.png`. Thresholds are a flat 1.0 and each condition's national median (an approximation of CMS's peer-group-median rule; the exact rule needs peer-group assignments from the IPPS HRRP supplemental file). The chance benchmark shuffles each condition's ratios across the hospitals that report it, 1,000 times.

## Actual penalties under CMS's peer-group rule (main analysis)

Uses the FY2026 IPPS final rule **HRRP Supplemental Data File**, which has each hospital's dual-eligible peer group, peer-group median ERR per condition, penalty indicators and payment reduction:
https://www.cms.gov/files/zip/fy2026-hospital-readmissions-reduction-program-supplemental-data-file.zip

```bash
python penalty_measure_count.py --supplemental "FR FY 2026.txt" --output results/
python plot_measure_count.py --table results/penalty_measure_count.csv --threshold peer --output results/penalty_figure.png
```

A condition counts when it has 25+ eligible discharges and its ERR exceeds the peer-group median; a hospital is penalized when its payment reduction is above 0%. The chance benchmark shuffles each condition's excess (ERR minus peer median) across hospitals within the same peer group. A logistic model estimates the odds of penalty per additional eligible condition, holding overall performance (mean excess) and dual proportion fixed.
