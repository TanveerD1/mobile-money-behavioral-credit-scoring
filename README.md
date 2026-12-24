# Mobile-Money Behavioral Credit Scoring

[![Launch Live Interactive Dashboard](https://img.shields.io/badge/Live_Dashboard-Launch_Interactive-0284C7?style=for-the-badge)](https://tanveerd1.github.io/mobile-money-behavioral-credit-scoring/)

**Portfolio Hub:** [tanveerd1.github.io](https://tanveerd1.github.io/) · **Flagship SaaS:** [BehaviorOS](https://github.com/TanveerD1/behavior-os-engine) · **Source:** [github.com/TanveerD1/mobile-money-behavioral-credit-scoring](https://github.com/TanveerD1/mobile-money-behavioral-credit-scoring)

**Score borrowers with no traditional credit history using everyday mobile-wallet habits—cutting 30-day defaults by 31.17% while proving urban-vs-rural fairness and explaining every decline.**

### Quick-Jump Table of Contents
- [2. TL;DR Executive Summary (30-Second Read)](#2-tldr-executive-summary-30-second-read)
- [3. The Real-World Business Problem (In Plain English)](#3-the-real-world-business-problem-in-plain-english)
- [4. The Psychology Behind Human Behavior Here](#4-the-psychology-behind-human-behavior-here)
- [5. Data Science Translated (Zero-Jargon Dictionary)](#5-data-science-translated-zero-jargon-dictionary)
- [6. Step-by-Step Pipeline Walkthrough (Input → Output)](#6-step-by-step-pipeline-walkthrough-input--output)
- [7. Visual Results & "How to Read Every Chart" Guide](#7-visual-results--how-to-read-every-chart-guide)
- [8. Benchmark Results & Concrete ROI Impact](#8-benchmark-results--concrete-roi-impact)
- [9. Data Provenance, Honest Limitations & 3-Command Quickstart](#9-data-provenance-honest-limitations--3-command-quickstart)

---

## 2. TL;DR Executive Summary (30-Second Read)

- **What it is:** An explainable credit-scoring engine that turns 90 days of mobile-money cash-flow habits into a simple **0–1000 Credit Score**, plain-language decline reasons, and an automatic urban-vs-rural fairness check.
- **Who it is for:** Digital lenders, fintech founders, microfinance institutions, credit-risk heads, and compliance officers serving "thin-file" borrowers without bank credit bureaus.
- **What goes in:** A table of 15,000 borrowers (`mobile_money_borrowers.csv`) describing 8 cash-flow habits, loan size, urban/rural tag, and whether each past loan defaulted within 30 days.
- **What comes out:** A calibrated scorecard, 4 visual audit charts, regulatory adverse-action reason codes for declined applicants (`outputs/sample_adverse_action_codes.csv`), and executive metrics (`outputs/summary_metrics.json`).
- **Bottom-line business impact:** Cuts the approved 30-day default rate from **12.56% down to 8.65%** (a **31.17% relative drop**) while still approving **86.99%** of borrowers—and passes the fair-lending Four-Fifths Rule with a **0.9786** Disparate Impact Ratio.

---

## 3. The Real-World Business Problem (In Plain English)

Across emerging markets, millions of hardworking entrepreneurs and households have **no formal bank credit score**—even though they pay bills, save money, and run daily transactions on mobile wallets.

Traditional lenders get stuck in a costly trap:
- **Reject everyone without a bureau file** → lose huge amounts of safe lending revenue.
- **Approve blindly or lean on location** → suffer painful default losses and risk unfair discrimination against rural communities.
- **Use a "black-box" AI** → get blocked by regulators because the lender cannot explain *why* an applicant was turned down.

**This project solves all three at once.** It predicts repayment risk from real financial habits, converts that risk into an easy 0–1000 score, hands every declined borrower clear reason codes, and audits rural vs. urban approval fairness automatically.

---

## 4. The Psychology Behind Human Behavior Here

Repayment is not just about how much money a person earns—it is about **financial resilience, self-control, and social accountability**:

1. **Shock Resilience Over Raw Income:** Two borrowers can earn the same monthly amount, yet the one who bounces back quickly after an unexpected expense (`income_shock_recovery_days`) is far less likely to miss a payment.
2. **Present Bias & Impulsive Spending:** Consistent micro-saving (`savings_jar_consistency`) signals future-oriented planning, whereas spikes in late-evening betting (`evening_betting_ratio`) reveal short-term impulse pressure that crowds out loan repayment.
3. **Social Trust & Reciprocity:** Healthy two-way peer transfers (`peer_transfer_reciprocity_index`) act like an informal safety net—borrowers embedded in reciprocal networks have backup support when cash gets tight, alongside reliable bill-paying habits (`utility_bill_punctuality`).

---

## 5. Data Science Translated (Zero-Jargon Dictionary)

> **Everyday Analogy:** Think of a seasoned loan officer who ignores your zip code and reads 90 days of your pocketbook habits like a diary—checking how steadily you save, whether you pay light bills on time, and how fast you recover after a rough week. Then the officer assigns a clean grade from 0 to 1000, writes down the top 3 reasons if someone has to be turned down, and asks an independent auditor to verify rural and urban applicants got treated fairly.

| Technical Term | Plain-English Meaning | Why It Matters Financially |
| :--- | :--- | :--- |
| **LightGBM** | A fast team of decision-making mini-trees that learns complex risk patterns from past borrowers. | Spots subtle combinations of cash-flow habits far better than simple yes/no checklists. |
| **Isotonic Calibration** | Adjusts raw model guesses so a predicted *"20% chance of default"* actually defaults ~20% of the time in real life. | Lets finance teams price interest rates and loan-loss reserves accurately without over- or under-reserving cash. |
| **0–1000 Scorecard (`PDO = 75`, anchor `680` at `10:1`)** | Translates probability of default into a familiar bank-style score where **+75 points doubles the odds of repaying on time**. | Gives executives, loan officers, and borrowers a single intuitive number (e.g., approve ≥ `560`). |
| **ROC-AUC (`0.7708`)** | Grades how well the model ranks risky vs. safe borrowers on a `0.50` (coin flip) to `1.00` (perfect) scale. | Higher ranking power means approving more good borrowers while blocking more bad loans. |
| **Gini Coefficient (`0.5415`)** | Standard banking shorthand equal to `2 × AUC − 1` (0 = useless, 1 = perfect). | Makes model performance instantly comparable to legacy bank scorecards. |
| **PR-AUC (`0.3860`)** | Measures how cleanly the model catches *rare* defaults without drowning reviewers in false alarms (baseline = `0.1256`). | Critical when most loans repay; shows our model flags defaults over **3× better** than guessing at random. |
| **SHAP (`TreeExplainer`)** | Breaks down each score to show *which exact habit pushed the risk up or down*, both across the portfolio and for one applicant. | Replaces scary "black-box AI" with audit-ready reason codes (`RC-01` to `RC-08`) required by regulators. |
| **Disparate Impact Ratio (`0.9786`)** | Rural approval rate divided by urban approval rate. Under the **Four-Fifths Rule**, **≥ 0.80** passes fair-lending checks. | Protects the lender from regulatory fines, reputational fallout, and accidentally shutting out rural towns. |
| **Demographic Parity Gap (`1.88 pp`)** | Simple difference in approval rates between urban (`87.78%`) and rural (`85.90%`) applicants. | Quantifies in plain percentage points how close the two cohorts' access to credit is. |
| **Equal Opportunity Gap (`0.57 pp`)** | Difference in the share of *creditworthy* urban (`91.12%`) vs. rural (`90.55%`) applicants who get approved. | Ensures reliable rural borrowers get approved at virtually the exact same rate as reliable urban borrowers. |

---

## 6. Step-by-Step Pipeline Walkthrough (Input → Output)

```mermaid
flowchart LR
    A["Input CSV<br/>mobile_money_borrowers.csv<br/>(15,000 borrowers)"] --> B["Split & Train LightGBM<br/>75% Train / 25% Holdout<br/>(3,750 unseen test borrowers)"]
    B --> C["Isotonic Calibration +<br/>0-1000 Scorecard<br/>(Cutoff = 560)"]
    C --> D["SHAP Reason Codes<br/>Global importance +<br/>Individual RC-01..RC-08"]
    C --> E["Urban vs. Rural<br/>Fairness Audit<br/>(DI = 0.9786 PASS)"]
    D --> F["sample_adverse_action_codes.csv<br/>& shap_global_importance.png/.html"]
    C --> G["roc_pr_curves.png/.html &<br/>credit_score_distribution.png/.html"]
    E --> H["fairness_audit_urban_rural.png/.html<br/>summary_metrics.json & .md"]
```

1. **Load Borrower History (`data/mobile_money_borrowers.csv`):** Reads 15,000 rows with 11 exact columns: `borrower_id`, `region_type` (`urban`/`rural`), `income_shock_recovery_days`, `evening_betting_ratio`, `savings_jar_consistency`, `peer_transfer_reciprocity_index`, `utility_bill_punctuality`, `airtime_topup_cv`, `avg_monthly_inflow_usd`, `loan_amount_usd`, and outcome `loan_default_30d`.
2. **Hold Out Unseen Test Borrowers:** Evaluates everything strictly on **3,750 unseen holdout borrowers** (`3,279` repaid on time, `471` defaulted within 30 days) so metrics are honest—never graded on memorized data.
3. **Train LightGBM + Calibrate Probabilities:** Fits the default-risk model and applies 3-fold isotonic calibration so risk probabilities match real repayment frequencies.
4. **Build the 0–1000 Scorecard:** Converts risk odds into a 0–1000 score anchored at `680` for 10:1 good-to-bad odds (`PDO = 75`), setting an approval cutoff at **`560`**.
5. **Explain Every Decline with SHAP:** Computes global habit rankings plus applicant-level adverse-action codes (e.g., `RC-01: Slow cash-flow recovery after income shocks`, `RC-04: Low reciprocal peer-transfer network stability`, `RC-05: Inconsistent utility / bill repayment punctuality`).
6. **Audit Urban vs. Rural Fairness:** Compares approval rate, good-borrower approval rate (Equal Opportunity TPR), and approved default rate across urban (`n = 2,168`) and rural (`n = 1,582`) holdout borrowers.
7. **Export Ready-to-Use Deliverables (`outputs/`):**
   - `roc_pr_curves.png` & `.html` — Ranking power diagnostics.
   - `credit_score_distribution.png` & `.html` — Score histogram and `560` approval gate.
   - `shap_global_importance.png` & `.html` — Top behavioral drivers.
   - `fairness_audit_urban_rural.png` & `.html` — Regional equity check.
   - `sample_adverse_action_codes.csv` — 15 declined applicants with plain-language SHAP reason codes (16 lines including header).
   - `summary_metrics.json` & `summary_report.md` — Exact headline metrics.

---

## 7. Visual Results & "How to Read Every Chart" Guide

*(Interactive Plotly versions with hover tooltips are inside `outputs/` and live on the [Interactive Dashboard](https://tanveerd1.github.io/mobile-money-behavioral-credit-scoring/).)*

### Chart 1: Out-of-Sample Discrimination (ROC & Precision-Recall Curves)

![Behavioral Credit PD Model ROC and Precision-Recall Curves](outputs/roc_pr_curves.png)

- **X-Axis & Y-Axis (In Plain Words):**
  - **Left panel (ROC Curve):** X-axis = share of good borrowers mistakenly flagged (False Positive Rate, 0 to 1); Y-axis = share of true defaults caught (True Positive Rate / Recall, 0 to 1).
  - **Right panel (Precision-Recall Curve):** X-axis = share of all defaults caught (Recall, 0 to 1); Y-axis = when the model flags someone as risky, how often it is actually right (Precision, 0 to 1).
- **What to Look For:**
  - **Left:** The solid **blue curve** (`LightGBM PD`, `AUC = 0.7708`, `Gini = 0.542`) should bow far **up and left** above the dashed gray diagonal line (`Random Baseline, AUC = 0.50`).
  - **Right:** The solid **teal curve** (`AP = 0.3860`) sits dramatically higher than the flat dashed gray line (`Base Default Rate = 12.6%`) across nearly the entire chart.
- **Business Decision Rule:**
  - Deploy a behavioral scorecard when ROC-AUC comfortably clears **0.70+** and PR-AUC stays multiples above the base default rate (here: **3.1×** baseline). If live production AUC ever drifts down near `0.65`, schedule an immediate recalibration or retrain.

### Chart 2: Calibrated 0–1000 Behavioral Credit Score Distribution

![Calibrated 0–1000 Behavioral Credit Score Distribution](outputs/credit_score_distribution.png)

- **X-Axis & Y-Axis (In Plain Words):**
  - **Horizontal (X-axis):** Behavioral Credit Score from `0` (highest risk) to `1000` (lowest risk).
  - **Vertical (Y-axis):** Number of unseen holdout borrowers falling into each score bracket (`n = 3,750` total).
- **What to Look For:**
  - **Teal bars** are borrowers who **repaid on time (`n = 3,279`)**; **salmon-red bars** stacked at the bottom are **30-day defaults (`n = 471`)**.
  - The vertical **dashed black line at `560`** is the approval gate: **left of `560` = Declined**, **right of `560` (light-mint shaded zone) = Approved (`87.0%` of applicants)**. Notice how red default bars concentrate heavily below `560` while teal safe borrowers tower between `600` and `850`.
- **Business Decision Rule:**
  - Keep the cutoff at **`560`** when targeting balanced growth (**87.0% approval**) with a **31.2% default drop**. To cut defaults further during an economic downturn, slide the dashed line right (e.g., to `600`); to expand market reach when capital is cheap, nudge it slightly left while tracking default reserves.

### Chart 3: Global SHAP Feature Attribution

![Global SHAP Feature Attribution](outputs/shap_global_importance.png)

- **X-Axis & Y-Axis (In Plain Words):**
  - **Horizontal (X-axis):** Average push each habit has on a borrower's default risk (`Mean |SHAP Value|`, longer = bigger influence).
  - **Vertical (Y-axis):** The 8 input features ranked from strongest driver at the top to smallest driver at the bottom.
- **What to Look For:**
  - The **top 3 drivers** (highlighted in **blue** and **teal**) are purely behavioral: **Income Shock Recovery Days (`0.528`)**, **Savings Jar Consistency (`0.510`)**, and **Evening Betting Ratio (`0.389`)**.
  - Next come **Utility Bill Punctuality (`0.330`)**, **Peer Transfer Reciprocity Index (`0.318`)**, and **Airtime Topup CV (`0.178`)** in **slate gray**. Raw loan size (`0.078`) and monthly inflow (`0.077`) matter far less—proving *habits beat wallet size*.
- **Business Decision Rule:**
  - Design product nudges and grace-period offers around the top bars—for instance, reward borrowers who build automatic savings-jar streaks or bounce back fast from shocks, and ensure customer-facing decline notices cite the exact top SHAP codes (`RC-01`–`RC-08`).

### Chart 4: Urban vs. Rural Fairness Audit

![Urban vs. Rural Fairness Audit](outputs/fairness_audit_urban_rural.png)

- **X-Axis & Y-Axis (In Plain Words):**
  - **Horizontal (X-axis):** Two borrower cohorts evaluated at cutoff `560`: **Urban (`n = 2,168`)** and **Rural (`n = 1,582`)**.
  - **Vertical (Y-axis):** Rate in percent (`0%` to `100%`).
- **What to Look For:**
  - **Blue bars (Approval Rate):** Nearly identical—`87.8%` Urban vs. `85.9%` Rural (`DP Gap = 1.9 pp`, **DI Ratio = `0.979`**, far above the `0.80` pass floor).
  - **Teal bars (Equal Opp. TPR — % of good borrowers approved):** Virtually tied at `91.1%` Urban vs. `90.5%` Rural (`EO Gap = 0.6 pp`).
  - **Burnt-orange bars (Default Rate Among Approved):** Low and balanced at `8.9%` Urban vs. `8.3%` Rural.
- **Business Decision Rule:**
  - Approve rollout only when the **DI Ratio stays ≥ `0.80`** and the **blue/teal bars match closely** across cohorts. If future data drifts below `0.85`, pause automated decisions and audit whether any proxy feature (like airtime volatility or network access) is unfairly penalizing rural borrowers.

---

## 8. Benchmark Results & Concrete ROI Impact

All numbers below come directly from `outputs/summary_metrics.json` (3,750 unseen holdout borrowers):

| Verified Metric | Result | What It Translates To in Business Terms |
| :--- | :---: | :--- |
| **Baseline Default Rate (Unscreened)** | `12.56%` | Roughly 1 in 8 loans defaults within 30 days if approved without scoring. |
| **Approved Default Rate (`Cutoff 560`)** | `8.65%` | Cuts default rate among funded loans by **3.91 percentage points** immediately. |
| **Relative Default Reduction** | **`31.17%`** | Nearly **one-third fewer defaulted loans**, directly protecting lender capital and lowering provisioning costs. |
| **Overall Approval Rate** | `86.99%` | Preserves nearly **9 out of 10** revenue-generating loans without choking growth. |
| **Discrimination (`ROC-AUC` / `Gini` / `PR-AUC`)** | `0.7708` / `0.5415` / `0.3860` | Ranks default risk over **3× better** than random guessing on Precision-Recall. |
| **Disparate Impact Ratio (Rural ÷ Urban)** | `0.9786` (**PASS**) | Clears the **≥ 0.80** Four-Fifths fair-lending bar with massive headroom (`DP Gap = 1.88 pp`). |
| **Equal Opportunity Gap (Good Borrowers)** | `0.57 pp` | Reliable urban (`91.12%`) and rural (`90.55%`) applicants get nearly identical access to credit. |
| **Decline Transparency** | `15` sample codes (`RC-01`–`RC-08`) | Every declined applicant receives ranked, human-readable reasons for compliance and coaching. |

---

## 9. Data Provenance, Honest Limitations & 3-Command Quickstart

- **Data Provenance:** All reported metrics, scorecards, SHAP reason codes, and fairness audits come from a **deterministic synthetic dataset** (`data/generate_synthetic_data.py`, `seed=42`; 15,000 simulated thin-file borrowers) engineered to mirror mobile-money cash-flow behaviors—**not** live M-Pesa statements, telecom records, or credit-bureau files.
- **Honest Statistical Assumptions & Limitations:**
  - **Proxy Validity:** Features like `evening_betting_ratio` and `savings_jar_consistency` are simulated signals; their true predictive weight varies by country, wallet platform, and customer segment.
  - **Reject-Inference Bias:** Real lending portfolios only observe repayment on *approved* loans. Training solely on funded loans creates blind spots unless paired with a small controlled random-approval cohort to check how declined profiles actually behave.
  - **Macroeconomic & Seasonal Drift:** Harvest cycles, inflation spikes, FX shocks, and limit changes shift real 30-day default rates and score calibration over time.
  - **Fairness Trade-offs:** Disparate Impact, Demographic Parity, and Equal Opportunity cannot all be made perfectly equal simultaneously whenever true base default rates differ between groups; thresholds must be aligned with local regulators (e.g., Central Bank of Kenya guidelines and Kenya Data Protection Act 2019).
- **Before Production Deployment:**
  - Retrain, recalibrate (isotonic/Platt scaling), and backtest out-of-time on consented live loan-repayment history, continuously monitoring Population Stability Index (PSI) and vintage defaults.
  - Obtain legal, compliance, credit-risk, and data-protection sign-off on consent wording, prohibited-proxy reviews, and adverse-action reason-code accuracy before automating live credit decisions.

### 3-Command Quickstart

```powershell
# 1. Install CPU-only dependencies
pip install -r requirements.txt

# 2. Generate deterministic synthetic mobile-money dataset (seed=42)
python data/generate_synthetic_data.py

# 3. Train LightGBM PD model, 0-1000 scorecard, SHAP codes, and fairness audit
python src/pipeline.py
```
