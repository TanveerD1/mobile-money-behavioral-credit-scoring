# Mobile-Money Behavioral Credit Scoring

[![Launch Live Interactive Dashboard](https://img.shields.io/badge/Live_Dashboard-Launch_Interactive-0284C7?style=for-the-badge)](https://tanveerd1.github.io/mobile-money-behavioral-credit-scoring/)

**Portfolio Hub:** [tanveerd1.github.io](https://tanveerd1.github.io/) · **Flagship SaaS:** [BehaviorOS](https://github.com/TanveerD1/behavior-os-engine) · **Source:** [github.com/TanveerD1/mobile-money-behavioral-credit-scoring](https://github.com/TanveerD1/mobile-money-behavioral-credit-scoring)

**Explainable Thin-File Underwriting, 0–1000 Calibrated Scorecard, SHAP Reason Codes, and Urban/Rural Fairness Auditing for Digital Lenders**

---

## Business Problem

Across East Africa and emerging markets, millions of creditworthy thin-file borrowers lack formal bureau histories. Traditional underwriting either rejects them outright—forfeiting massive lending volume—or relies on coarse geographic proxies that violate fair-lending norms and fail to detect behavioral cash-flow distress (such as late-evening betting spikes or slow recovery from income shocks).

Fintech lenders (M-KOPA, Tala, Branch, Pula, 4G Capital) need **bureau-free behavioral scoring** that simultaneously delivers:
1. Strong out-of-sample default discrimination (`ROC-AUC`, `Gini`).
2. Transparent applicant-level **adverse-action reason codes** for regulatory compliance.
3. Quantitative **urban vs. rural fairness audits** before production rollout.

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

## Data Provenance, Assumptions & Limitations

- **Data Provenance:** All reported metrics, scorecards, SHAP reason codes, and fairness plots are generated from a deterministic synthetic dataset (`data/generate_synthetic_data.py`, `seed=42`; 15,000 simulated thin-file borrowers) engineered to mirror mobile-money cash-flow signals and credit distress—**not** live M-Pesa statements, telecom records, or credit-bureau histories.
- **Key Statistical Assumptions:**
  - **Behavioral Proxy Validity:** Features such as evening betting ratio, airtime regularity, and savings-jar consistency are simulated proxies; actual predictive power and correlation with repayment capacity vary by market, mobile wallet ecosystem, and borrower segment.
  - **Reject-Inference Bias:** Live lending logs observe repayment outcomes only for *approved* applicants. Training solely on funded loans introduces selection bias unless paired with controlled random-approval exploration ("champion/challenger" accept-all cohorts) or documented reject-inference adjustments.
  - **Macroeconomic Label Drift:** Default definitions (e.g., 30-day DPD) and risk-score calibration shift across inflation spikes, agricultural harvest cycles, FX shocks, and product-limit changes.
  - **Context-Dependent Fairness Definitions:** Disparate Impact Ratio, Demographic Parity Gap, and Equal Opportunity TPR Gap depend directly on how protected/sensitive attributes (such as urban vs. rural classification) are defined and cannot simultaneously be equalized under differing base rates; acceptable thresholds require regulatory alignment (e.g., Central Bank of Kenya guidelines and Kenya Data Protection Act 2019).
- **Before Production Deployment:**
  - Re-train, recalibrate (isotonic/Platt scaling), and backtest out-of-time on consented live loan-performance data, monitoring Population Stability Index (PSI), calibration drift, and vintage default rates continuously.
  - Secure legal, compliance, credit-risk, and data-protection sign-off on consent language, feature governance (excluding prohibited proxies), adverse-action reason-code accuracy, and fair-lending tolerances prior to automated credit decisions.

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
