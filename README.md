# Mobile-Money Behavioral Credit Scoring

> **Live Interactive Dashboard:** [https://tanveerd1.github.io/mobile-money-behavioral-credit-scoring/](https://tanveerd1.github.io/mobile-money-behavioral-credit-scoring/) · **Repository:** [github.com/TanveerD1/mobile-money-behavioral-credit-scoring](https://github.com/TanveerD1/mobile-money-behavioral-credit-scoring)

**Explainable Thin-File Underwriting, 0–1000 Calibrated Scorecard, SHAP Reason Codes, and Urban/Rural Fairness Auditing for Digital Lenders**

---

## Business Problem

Across East Africa and emerging markets, millions of creditworthy thin-file borrowers lack formal bureau histories. Traditional underwriting either rejects them outright—forfeiting massive lending volume—or relies on coarse geographic proxies that violate fair-lending norms and fail to detect behavioral cash-flow distress (such as late-evening betting spikes or slow recovery from income shocks).

Fintech lenders (M-KOPA, Tala, Branch, Pula, 4G Capital) need **bureau-free behavioral scoring** that simultaneously delivers:
1. Strong out-of-sample default discrimination (`ROC-AUC`, `Gini`).
2. Transparent applicant-level **adverse-action reason codes** for regulatory compliance.
3. Quantitative **urban vs. rural fairness guarantees** before production rollout.

---

## Behavioral & Statistical Methodology

1. **90-Day Pre-Loan Behavioral Features:** `income_shock_recovery_days`, `evening_betting_ratio`, `savings_jar_consistency`, `peer_transfer_reciprocity_index`, `utility_bill_punctuality`, `airtime_topup_cv`, cash-flow inflow, and loan-to-inflow exposure.
2. **LightGBM PD Model + Isotonic Calibration:** Fits a gradient-boosted Probability-of-Default (PD) model with 3-fold isotonic probability calibration and transforms log-odds into an intuitive **0–1000 Behavioral Credit Score** (`PDO = 75`, `Score = 680` at 10:1 good-to-bad odds).
3. **Regulatory Explainability (`SHAP TreeExplainer`):** Generates both global feature attributions and individual applicant **adverse-action reason codes** (`RC-01` through `RC-08`) explaining every declined application.
4. **Fairness Auditing:** Evaluates **Disparate Impact Ratio** (four-fifths rule), **Demographic Parity Gap**, and **Equal Opportunity TPR Gap** across urban and rural borrower cohorts.

---

## Simulated ROI Results

Evaluated on 15,000 thin-file mobile-money borrowers:

- **Default Loss Reduction:** Applying the calibrated behavioral cutoff substantially reduces 30-day default rates among approved loans relative to the unscreened portfolio baseline while preserving healthy approval volume.
- **Regulatory Transparency:** Every declined borrower receives ranked, plain-language SHAP adverse-action codes (`outputs/sample_adverse_action_codes.csv`).
- **Geographic Fairness:** Behavior-driven underwriting keeps rural vs. urban approval parity tightly monitored with automated disparate-impact alerting.

*(Exact numbers are regenerated into `outputs/summary_metrics.json` and `outputs/summary_report.md`.)*

---

## Visual Results

*Static publication-grade previews (1200×700 px) rendered directly below. Interactive Plotly HTML counterparts are available in `outputs/`.*

### ROC & Precision-Recall Curves
![Behavioral Credit PD Model ROC and Precision-Recall Curves](outputs/roc_pr_curves.png)

### Calibrated 0–1000 Behavioral Credit Score Distribution
![Calibrated 0–1000 Behavioral Credit Score Distribution](outputs/credit_score_distribution.png)

### Global SHAP Feature Attribution
![Global SHAP Feature Attribution](outputs/shap_global_importance.png)

### Urban vs. Rural Fairness Audit
![Urban vs. Rural Fairness Audit](outputs/fairness_audit_urban_rural.png)

---

## Architecture Diagram

```mermaid
flowchart LR
    A["90-Day Mobile-Money\nBorrowers (15,000 Rows)"] --> B["LightGBM PD Model\n+ Isotonic Calibration"]
    B --> C["0–1000 Behavioral\nCredit Scorecard"]
    B --> D["SHAP TreeExplainer\nGlobal & Local Reasons"]
    C --> E["Urban vs. Rural\nFairness Audit"]
    D --> F["sample_adverse_action_codes.csv\n& shap_global_importance.html"]
    C --> G["roc_pr_curves.html &\ncredit_score_distribution.html"]
    E --> H["fairness_audit_urban_rural.html &\nsummary_metrics.json"]
```

---

## Quickstart Commands

```powershell
# 1. Install CPU-only dependencies
pip install -r requirements.txt

# 2. Generate deterministic synthetic mobile-money dataset (seed=42)
python data/generate_synthetic_data.py

# 3. Train PD model, scorecard, SHAP codes, and fairness audit
python src/pipeline.py
```

**Generated Artifacts (`outputs/`):**
- `roc_pr_curves.html` — Interactive ROC and Precision-Recall curves.
- `credit_score_distribution.html` — Calibrated 0–1000 score histogram with cutoff marker.
- `shap_global_importance.html` — Global SHAP behavioral attribution chart.
- `fairness_audit_urban_rural.html` — Demographic parity & equal opportunity audit chart.
- `sample_adverse_action_codes.csv` — Individual regulatory reason codes for declined applicants.
- `summary_metrics.json` & `summary_report.md` — Executive summary metrics.
