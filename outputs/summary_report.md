# Mobile-Money Behavioral Credit Scoring — Execution Summary

- **Model:** `LightGBM` + Isotonic Calibration (0–1000 Scorecard)
- **Holdout Discrimination:** ROC-AUC = 0.7708, Gini = 0.5415, PR-AUC = 0.3860
- **Approval Cutoff:** 560 (87.0% approved)
- **Default Rate Reduction:** 12.56% → 8.65% (31.2% relative reduction)

## Urban vs. Rural Fairness Audit

| Cohort | Approval Rate | Equal Opp TPR (Good) | Approved Default Rate | Mean Score |
|---|---:|---:|---:|---:|
| Urban | 87.8% | 91.1% | 8.9% | 682 |
| Rural | 85.9% | 90.5% | 8.3% | 676 |

- **Disparate Impact Ratio:** 0.979 (Four-Fifths Rule ≥ 0.80: `PASS`)
- **Equal Opportunity Gap:** 0.57 percentage points
- **Sample Adverse-Action Codes Exported:** `outputs/sample_adverse_action_codes.csv` (15 declined cases)
