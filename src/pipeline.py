"""End-to-end thin-file mobile-money behavioral credit scoring pipeline:
LightGBM PD model, calibrated 0–1000 Behavioral Credit Score, SHAP local
adverse-action reason codes, and urban vs. rural fairness auditing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split


FEATURE_COLS: list[str] = [
    "income_shock_recovery_days",
    "evening_betting_ratio",
    "savings_jar_consistency",
    "peer_transfer_reciprocity_index",
    "utility_bill_punctuality",
    "airtime_topup_cv",
    "avg_monthly_inflow_usd",
    "loan_amount_usd",
]

REASON_CODE_LABELS: dict[str, tuple[str, str]] = {
    "income_shock_recovery_days": ("RC-01", "Slow cash-flow recovery after income shocks"),
    "evening_betting_ratio": ("RC-02", "Elevated late-evening high-variance wagering ratio"),
    "savings_jar_consistency": ("RC-03", "Irregular micro-savings wallet deposits"),
    "peer_transfer_reciprocity_index": ("RC-04", "Low reciprocal peer-transfer network stability"),
    "utility_bill_punctuality": ("RC-05", "Inconsistent utility / bill repayment punctuality"),
    "airtime_topup_cv": ("RC-06", "High volatility in airtime recharge cadence"),
    "avg_monthly_inflow_usd": ("RC-07", "Low 90-day average mobile-money inflow volume"),
    "loan_amount_usd": ("RC-08", "Requested principal elevated relative to cash flow"),
}


def pd_to_credit_score(pd_prob: np.ndarray) -> np.ndarray:
    """Transform calibrated Probability of Default into a 0–1000 Behavioral Credit Score.
    Higher score indicates lower default risk. Uses standard log-odds scaling.
    """
    p = np.clip(pd_prob, 1e-4, 1.0 - 1e-4)
    odds_good = (1.0 - p) / p
    # Anchor: 10:1 good:bad odds => 680, PDO = 75 points
    raw_score = 680.0 + (75.0 / np.log(2.0)) * np.log(odds_good / 10.0)
    return np.clip(np.rint(raw_score), 0, 1000).astype(int)


def build_roc_pr_plot(y_true: np.ndarray, y_prob: np.ndarray, roc_auc: float, pr_auc: float, out_path: Path) -> None:
    """Generate interactive Plotly ROC & Precision-Recall curves."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"ROC Curve (AUC = {roc_auc:.4f})",
            f"Precision-Recall Curve (AP = {pr_auc:.4f})",
        ),
        horizontal_spacing=0.12,
    )
    fig.add_trace(
        go.Scatter(x=fpr, y=tpr, mode="lines", name="LightGBM PD", line=dict(color="#1E40AF", width=3)),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(color="#94A3B8", dash="dash")),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=rec, y=prec, mode="lines", name="Precision-Recall", line=dict(color="#0D9488", width=3), showlegend=False),
        row=1, col=2,
    )
    fig.update_layout(
        title="Behavioral Credit PD Model — Out-of-Sample Discrimination Performance",
        template="plotly_white",
        height=460,
    )
    fig.update_xaxes(title_text="False Positive Rate", row=1, col=1)
    fig.update_yaxes(title_text="True Positive Rate", row=1, col=1)
    fig.update_xaxes(title_text="Recall (Defaults Caught)", row=1, col=2)
    fig.update_yaxes(title_text="Precision", row=1, col=2)
    fig.write_html(out_path, include_plotlyjs="cdn")


def build_roc_pr_plot_png(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    roc_auc: float,
    pr_auc: float,
    out_path: Path,
) -> None:
    """Save crisp 1200x700 static PNG ROC & Precision-Recall curves."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    gini = 2.0 * roc_auc - 1.0
    baseline_rate = float(np.mean(y_true))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 7), dpi=100, facecolor="#FFFFFF", gridspec_kw={"wspace": 0.22})
    for ax in (ax1, ax2):
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#CBD5E1")
        ax.grid(color="#E2E8F0", linewidth=0.8, zorder=0)
        ax.tick_params(colors="#0F172A", labelsize=9.5)

    # ROC Curve
    ax1.fill_between(fpr, tpr, color="#1E40AF", alpha=0.09, zorder=2)
    ax1.plot(fpr, tpr, color="#1E40AF", linewidth=2.6, label=f"LightGBM PD (AUC = {roc_auc:.4f})", zorder=3)
    ax1.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=1.6, label="Random Baseline (AUC = 0.50)", zorder=2)
    ax1.set_title(f"ROC Curve (AUC = {roc_auc:.4f}, Gini = {gini:.3f})", fontsize=11.8, fontweight="bold", color="#0F172A", pad=10)
    ax1.set_xlabel("False Positive Rate", fontsize=10.5, fontweight="bold", color="#0F172A", labelpad=8)
    ax1.set_ylabel("True Positive Rate (Recall)", fontsize=10.5, fontweight="bold", color="#0F172A", labelpad=8)
    ax1.set_xlim(-0.01, 1.01)
    ax1.set_ylim(-0.01, 1.02)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=9.2)

    # PR Curve
    ax2.fill_between(rec, prec, color="#0D9488", alpha=0.09, zorder=2)
    ax2.plot(rec, prec, color="#0D9488", linewidth=2.6, label=f"LightGBM PD (AP = {pr_auc:.4f})", zorder=3)
    ax2.axhline(baseline_rate, color="#94A3B8", linestyle="--", linewidth=1.6, label=f"Base Default Rate ({baseline_rate:.1%})", zorder=2)
    ax2.set_title(f"Precision-Recall Curve (AP = {pr_auc:.4f})", fontsize=11.8, fontweight="bold", color="#0F172A", pad=10)
    ax2.set_xlabel("Recall (Defaults Caught)", fontsize=10.5, fontweight="bold", color="#0F172A", labelpad=8)
    ax2.set_ylabel("Precision", fontsize=10.5, fontweight="bold", color="#0F172A", labelpad=8)
    ax2.set_xlim(-0.01, 1.01)
    ax2.set_ylim(0.0, 1.02)
    ax2.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=9.2)

    fig.text(
        0.065,
        0.935,
        "Behavioral Credit PD Model — Out-of-Sample Discrimination",
        fontsize=15.5,
        fontweight="bold",
        color="#0F172A",
    )
    fig.text(
        0.065,
        0.892,
        f"Holdout Evaluation (n = {len(y_true):,} Borrowers)  |  Isotonic-Calibrated Probability of Default",
        fontsize=10.5,
        color="#475569",
    )

    fig.subplots_adjust(left=0.068, right=0.968, top=0.80, bottom=0.125)
    fig.savefig(out_path, dpi=100, facecolor="#FFFFFF")
    plt.close(fig)


def build_score_distribution_plot(
    eval_df: pd.DataFrame,
    cutoff_score: int,
    out_path: Path,
) -> None:
    """Plot 0–1000 Behavioral Credit Score distribution by repayment outcome."""
    fig = go.Figure()
    for label_val, name, color in [(0, "Repaid On Time", "#0D9488"), (1, "30-Day Default", "#DC2626")]:
        sub = eval_df.loc[eval_df["loan_default_30d"] == label_val, "behavioral_score"]
        fig.add_trace(
            go.Histogram(
                x=sub,
                name=f"{name} (n={len(sub):,})",
                marker_color=color,
                opacity=0.65,
                nbinsx=40,
            )
        )
    fig.add_vline(
        x=cutoff_score,
        line_dash="dash",
        line_color="#0F172A",
        annotation_text=f"Approval Cutoff ({cutoff_score})",
        annotation_position="top left",
    )
    fig.update_layout(
        title="Calibrated 0–1000 Behavioral Credit Score Distribution",
        template="plotly_white",
        barmode="overlay",
        xaxis=dict(title="Behavioral Credit Score (0–1000)", range=[0, 1000]),
        yaxis=dict(title="Borrower Count"),
        height=480,
    )
    fig.write_html(out_path, include_plotlyjs="cdn")


def build_score_distribution_plot_png(
    eval_df: pd.DataFrame,
    cutoff_score: int,
    default_reduction_pct: float,
    approval_rate_pct: float,
    out_path: Path,
) -> None:
    """Save crisp 1200x700 static PNG 0–1000 Behavioral Credit Score Distribution."""
    fig, ax = plt.subplots(figsize=(12, 7), dpi=100, facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    bins = np.linspace(0, 1000, 41)
    for label_val, name, color in [(0, "Repaid On Time", "#0D9488"), (1, "30-Day Default", "#DC2626")]:
        sub = eval_df.loc[eval_df["loan_default_30d"] == label_val, "behavioral_score"]
        ax.hist(
            sub,
            bins=bins,
            color=color,
            alpha=0.58,
            edgecolor="#FFFFFF",
            linewidth=0.5,
            label=f"{name} (n={len(sub):,})",
            zorder=3,
        )

    ax.axvline(cutoff_score, color="#0F172A", linestyle="--", linewidth=2.0, zorder=4)
    y_top = ax.get_ylim()[1]
    ax.set_ylim(0, y_top * 1.18)

    # Shaded subtle approve region cue
    ax.axvspan(cutoff_score, 1000, color="#0D9488", alpha=0.045, zorder=1)
    ax.text(
        cutoff_score - 14,
        y_top * 1.11,
        f"← Declined\nCutoff: {cutoff_score}",
        ha="right",
        va="top",
        fontsize=9.3,
        fontweight="bold",
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.8),
    )
    ax.text(
        cutoff_score + 14,
        y_top * 1.11,
        f"Approved →\n({approval_rate_pct:.1f}% approved)",
        ha="left",
        va="top",
        fontsize=9.3,
        fontweight="bold",
        color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0FDFA", edgecolor="#99F6E4", linewidth=0.8),
    )

    ax.set_xlim(0, 1000)
    ax.set_xticks(np.arange(0, 1001, 100))
    ax.set_xlabel("Behavioral Credit Score (0–1000, Higher = Lower Default Risk)", fontsize=11, fontweight="bold", color="#0F172A", labelpad=8)
    ax.set_ylabel("Borrower Count (Holdout Cohort)", fontsize=11, fontweight="bold", color="#0F172A", labelpad=8)
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.8, zorder=0)
    ax.tick_params(colors="#0F172A", labelsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=9.8)

    fig.text(
        0.075,
        0.935,
        "Calibrated 0–1000 Behavioral Credit Score Distribution",
        fontsize=15.5,
        fontweight="bold",
        color="#0F172A",
    )
    fig.text(
        0.075,
        0.892,
        f"Anchor: 680 at 10:1 Good:Bad Odds (PDO = 75)  |  Default Rate Reduction at Cutoff {cutoff_score}: {default_reduction_pct:.1f}%",
        fontsize=10.5,
        color="#475569",
    )

    fig.subplots_adjust(left=0.075, right=0.96, top=0.825, bottom=0.115)
    fig.savefig(out_path, dpi=100, facecolor="#FFFFFF")
    plt.close(fig)


def build_shap_plot(shap_mat: np.ndarray, feature_names: list[str], out_path: Path) -> dict[str, float]:
    """Generate interactive Plotly global SHAP attribution bar chart."""
    mean_abs = np.mean(np.abs(shap_mat), axis=0)
    imp_df = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs}).sort_values("mean_abs_shap", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=imp_df["mean_abs_shap"],
            y=imp_df["feature"].str.replace("_", " ").str.title(),
            orientation="h",
            marker=dict(color="#1E40AF"),
            text=imp_df["mean_abs_shap"].map(lambda v: f"{v:.3f}"),
            textposition="outside",
        )
    )
    fig.update_layout(
        title="LightGBM Behavioral Credit Model — Global SHAP Feature Attribution",
        template="plotly_white",
        xaxis=dict(title="Mean |SHAP Value| (Impact on Default Log-Odds)"),
        height=480,
        margin=dict(l=230, r=70, t=70, b=50),
    )
    fig.write_html(out_path, include_plotlyjs="cdn")
    return {
        str(r["feature"]): round(float(r["mean_abs_shap"]), 4)
        for _, r in imp_df.sort_values("mean_abs_shap", ascending=False).iterrows()
    }


def build_shap_plot_png(
    global_shap: dict[str, float],
    model_name: str,
    roc_auc: float,
    out_path: Path,
) -> None:
    """Save crisp 1200x700 static PNG Global SHAP Feature Attribution chart."""
    items = sorted(global_shap.items(), key=lambda kv: kv[1])
    labels = [
        k.replace("_", " ").title().replace("Usd", "USD").replace("Cv", "CV")
        for k, _ in items
    ]
    values = [v for _, v in items]
    colors = ["#64748B" if i < len(values) - 3 else ("#1E40AF" if i == len(values) - 1 else "#0D9488") for i in range(len(values))]

    fig, ax = plt.subplots(figsize=(12, 7), dpi=100, facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, values, height=0.62, color=colors, edgecolor="none", zorder=3)

    v_max = max(values) if values else 1.0
    for bar, val in zip(bars, values):
        ax.text(
            val + v_max * 0.018,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.3f}",
            va="center",
            ha="left",
            fontsize=9.6,
            fontweight="bold",
            color="#0F172A",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10.0, fontweight="bold", color="#0F172A")
    ax.set_xlim(0, v_max * 1.18)
    ax.set_xlabel("Mean |SHAP Value| (Impact on Default Log-Odds)", fontsize=11, fontweight="bold", color="#0F172A", labelpad=8)
    ax.grid(axis="x", color="#E2E8F0", linewidth=0.8, zorder=0)
    ax.tick_params(axis="x", colors="#0F172A", labelsize=9.5)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")

    fig.text(
        0.055,
        0.935,
        f"{model_name} Behavioral Credit Model — Global SHAP Attribution",
        fontsize=15.5,
        fontweight="bold",
        color="#0F172A",
    )
    fig.text(
        0.055,
        0.892,
        f"Holdout ROC-AUC = {roc_auc:.4f}  |  Top Behavioral Drivers Powering Adverse-Action Reason Codes (RC-01 to RC-08)",
        fontsize=10.2,
        color="#475569",
    )

    fig.subplots_adjust(left=0.27, right=0.955, top=0.825, bottom=0.12)
    fig.savefig(out_path, dpi=100, facecolor="#FFFFFF")
    plt.close(fig)


def build_fairness_audit_plot(fairness_metrics: dict[str, Any], out_path: Path) -> None:
    """Plot Urban vs. Rural Demographic Parity & Equal Opportunity checks."""
    groups = ["urban", "rural"]
    approval = [fairness_metrics["by_region"][g]["approval_rate"] * 100.0 for g in groups]
    tpr_repaid = [fairness_metrics["by_region"][g]["equal_opportunity_tpr_good"] * 100.0 for g in groups]
    bad_rate = [fairness_metrics["by_region"][g]["approved_bad_rate"] * 100.0 for g in groups]

    fig = go.Figure(
        data=[
            go.Bar(name="Approval Rate (%)", x=["Urban", "Rural"], y=approval, marker_color="#1E40AF",
                   text=[f"{v:.1f}%" for v in approval], textposition="outside"),
            go.Bar(name="Equal Opportunity TPR (% Good Approved)", x=["Urban", "Rural"], y=tpr_repaid, marker_color="#0D9488",
                   text=[f"{v:.1f}%" for v in tpr_repaid], textposition="outside"),
            go.Bar(name="Default Rate Among Approved (%)", x=["Urban", "Rural"], y=bad_rate, marker_color="#D97706",
                   text=[f"{v:.1f}%" for v in bad_rate], textposition="outside"),
        ]
    )
    fig.update_layout(
        title=(
            f"Fairness Audit (Urban vs. Rural) — "
            f"DI Ratio = {fairness_metrics['disparate_impact_ratio']:.3f} | "
            f"EO Gap = {fairness_metrics['equal_opportunity_gap_pp']:.1f} pp"
        ),
        template="plotly_white",
        barmode="group",
        yaxis=dict(title="Rate (%)", range=[0, 108]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=490,
    )
    fig.write_html(out_path, include_plotlyjs="cdn")


def build_fairness_audit_plot_png(fairness_metrics: dict[str, Any], out_path: Path) -> None:
    """Save crisp 1200x700 static PNG Urban vs. Rural Fairness Audit chart."""
    groups = ["urban", "rural"]
    x_labels = [
        f"Urban\n(n={fairness_metrics['by_region']['urban']['n_borrowers']:,})",
        f"Rural\n(n={fairness_metrics['by_region']['rural']['n_borrowers']:,})",
    ]
    approval = [fairness_metrics["by_region"][g]["approval_rate"] * 100.0 for g in groups]
    tpr_repaid = [fairness_metrics["by_region"][g]["equal_opportunity_tpr_good"] * 100.0 for g in groups]
    bad_rate = [fairness_metrics["by_region"][g]["approved_bad_rate"] * 100.0 for g in groups]

    fig, ax = plt.subplots(figsize=(12, 7), dpi=100, facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    x = np.arange(len(groups))
    width = 0.24
    series = [
        ("Approval Rate (%)", approval, "#1E40AF", -width),
        ("Equal Opp. TPR (% Good Approved)", tpr_repaid, "#0D9488", 0.0),
        ("Default Rate Among Approved (%)", bad_rate, "#D97706", width),
    ]

    for lbl, vals, color, offset in series:
        bars = ax.bar(x + offset, vals, width=width * 0.92, label=lbl, color=color, zorder=3)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.6,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9.8,
                fontweight="bold",
                color="#0F172A",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=11, fontweight="bold", color="#0F172A")
    ax.set_ylim(0, 112)
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_ylabel("Rate (%)", fontsize=11, fontweight="bold", color="#0F172A", labelpad=8)
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.8, zorder=0)
    ax.tick_params(axis="y", colors="#0F172A", labelsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=3,
        frameon=False,
        fontsize=9.6,
    )

    status = "PASS" if fairness_metrics["passes_four_fifths_rule"] else "REVIEW"
    fig.text(
        0.075,
        0.935,
        "Fairness Audit: Urban vs. Rural Borrower Cohorts",
        fontsize=15.5,
        fontweight="bold",
        color="#0F172A",
    )
    fig.text(
        0.075,
        0.892,
        f"Cutoff Score = {fairness_metrics['cutoff_score']}  |  DI Ratio = {fairness_metrics['disparate_impact_ratio']:.3f} "
        f"(Four-Fifths Rule ≥ 0.80: {status})  |  DP Gap = {fairness_metrics['demographic_parity_gap_pp']:.1f} pp  |  "
        f"EO Gap = {fairness_metrics['equal_opportunity_gap_pp']:.1f} pp",
        fontsize=10.1,
        color="#475569",
    )

    fig.subplots_adjust(left=0.075, right=0.96, top=0.80, bottom=0.115)
    fig.savefig(out_path, dpi=100, facecolor="#FFFFFF")
    plt.close(fig)


class BehavioralCreditPipeline:
    """LightGBM credit scorecard, SHAP reason-code engine, and fairness auditor."""

    def __init__(self, cutoff_score: int = 560) -> None:
        self.cutoff_score = cutoff_score

    def _fit_model(self, x_train: pd.DataFrame, y_train: np.ndarray) -> tuple[Any, str]:
        """Train LightGBM classifier (with sklearn fallback only if lightgbm unavailable)."""
        try:
            import lightgbm as lgb  # type: ignore

            model = lgb.LGBMClassifier(
                n_estimators=260,
                learning_rate=0.04,
                num_leaves=31,
                subsample=0.85,
                colsample_bytree=0.85,
                min_child_samples=40,
                random_state=42,
                verbose=-1,
                n_jobs=4,
            )
            model.fit(x_train, y_train)
            return model, "LightGBM"
        except Exception:
            from sklearn.ensemble import HistGradientBoostingClassifier

            model = HistGradientBoostingClassifier(
                max_iter=240, learning_rate=0.04, max_leaf_nodes=31, random_state=42
            )
            model.fit(x_train, y_train)
            return model, "HistGradientBoosting"

    def run(self, data_dir: Path, outputs_dir: Path) -> dict[str, Any]:
        outputs_dir.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(data_dir / "mobile_money_borrowers.csv")

        x = df[FEATURE_COLS]
        y = df["loan_default_30d"].to_numpy(dtype=int)

        x_train, x_test, y_train, y_test, idx_train, idx_test = train_test_split(
            x, y, np.arange(len(df)), test_size=0.25, random_state=42, stratify=y
        )

        base_model, model_name = self._fit_model(x_train, y_train)
        calibrator = CalibratedClassifierCV(base_model, method="isotonic", cv=3)
        calibrator.fit(x_train, y_train)

        pred_pd = calibrator.predict_proba(x_test)[:, 1]
        roc_auc = float(roc_auc_score(y_test, pred_pd))
        pr_auc = float(average_precision_score(y_test, pred_pd))
        gini = 2.0 * roc_auc - 1.0

        eval_df = df.iloc[idx_test].copy().reset_index(drop=True)
        eval_df["pred_pd"] = np.round(pred_pd, 4)
        eval_df["behavioral_score"] = pd_to_credit_score(pred_pd)
        eval_df["approved"] = (eval_df["behavioral_score"] >= self.cutoff_score).astype(int)

        # SHAP local & global attributions
        import shap  # type: ignore

        shap_sample_size = min(1500, len(x_test))
        x_shap = x_test.iloc[:shap_sample_size]
        explainer = shap.TreeExplainer(base_model)
        sv = explainer.shap_values(x_shap)
        if isinstance(sv, list):
            shap_mat = np.asarray(sv[1], dtype=float)
        else:
            shap_mat = np.asarray(sv, dtype=float)

        global_shap = build_shap_plot(shap_mat, FEATURE_COLS, outputs_dir / "shap_global_importance.html")
        build_shap_plot_png(global_shap, model_name, roc_auc, outputs_dir / "shap_global_importance.png")

        # Generate sample regulatory adverse-action reason codes for declined applicants
        declined_rows: list[dict[str, Any]] = []
        eval_shap_df = eval_df.iloc[:shap_sample_size]
        declined_positions = np.where(eval_shap_df["approved"].to_numpy() == 0)[0][:15]
        for pos in declined_positions:
            contribs = shap_mat[pos]
            top_idx = np.argsort(contribs)[::-1][:3]
            codes = [
                f"{REASON_CODE_LABELS[FEATURE_COLS[j]][0]}: {REASON_CODE_LABELS[FEATURE_COLS[j]][1]} (+{contribs[j]:.2f})"
                for j in top_idx if contribs[j] > 0
            ]
            declined_rows.append({
                "borrower_id": str(eval_shap_df.iloc[pos]["borrower_id"]),
                "region_type": str(eval_shap_df.iloc[pos]["region_type"]),
                "behavioral_score": int(eval_shap_df.iloc[pos]["behavioral_score"]),
                "pred_pd": float(eval_shap_df.iloc[pos]["pred_pd"]),
                "top_adverse_action_codes": " | ".join(codes),
            })
        pd.DataFrame(declined_rows).to_csv(outputs_dir / "sample_adverse_action_codes.csv", index=False)

        # Fairness checks across urban vs. rural
        by_region: dict[str, dict[str, float]] = {}
        for grp in ["urban", "rural"]:
            sub = eval_df.loc[eval_df["region_type"] == grp]
            good_sub = sub.loc[sub["loan_default_30d"] == 0]
            app_sub = sub.loc[sub["approved"] == 1]
            by_region[grp] = {
                "n_borrowers": int(len(sub)),
                "approval_rate": round(float(sub["approved"].mean()), 4),
                "equal_opportunity_tpr_good": round(float(good_sub["approved"].mean()), 4),
                "base_default_rate": round(float(sub["loan_default_30d"].mean()), 4),
                "approved_bad_rate": round(float(app_sub["loan_default_30d"].mean()) if len(app_sub) > 0 else 0.0, 4),
                "mean_score": round(float(sub["behavioral_score"].mean()), 1),
            }

        u_app = by_region["urban"]["approval_rate"]
        r_app = by_region["rural"]["approval_rate"]
        di_ratio = min(u_app, r_app) / max(u_app, r_app) if max(u_app, r_app) > 0 else 1.0
        dp_gap_pp = abs(u_app - r_app) * 100.0
        eo_gap_pp = abs(by_region["urban"]["equal_opportunity_tpr_good"] - by_region["rural"]["equal_opportunity_tpr_good"]) * 100.0

        fairness_metrics = {
            "cutoff_score": self.cutoff_score,
            "by_region": by_region,
            "disparate_impact_ratio": round(di_ratio, 4),
            "passes_four_fifths_rule": bool(di_ratio >= 0.80),
            "demographic_parity_gap_pp": round(dp_gap_pp, 2),
            "equal_opportunity_gap_pp": round(eo_gap_pp, 2),
        }

        # Portfolio default reduction simulation
        baseline_bad_rate = float(eval_df["loan_default_30d"].mean())
        approved_bad_rate = float(eval_df.loc[eval_df["approved"] == 1, "loan_default_30d"].mean())
        default_reduction_pct = 100.0 * (1.0 - approved_bad_rate / max(baseline_bad_rate, 1e-6))

        # Plots
        build_roc_pr_plot(y_test, pred_pd, roc_auc, pr_auc, outputs_dir / "roc_pr_curves.html")
        build_roc_pr_plot_png(y_test, pred_pd, roc_auc, pr_auc, outputs_dir / "roc_pr_curves.png")
        build_score_distribution_plot(eval_df, self.cutoff_score, outputs_dir / "credit_score_distribution.html")
        build_score_distribution_plot_png(
            eval_df,
            self.cutoff_score,
            default_reduction_pct,
            100.0 * float(eval_df["approved"].mean()),
            outputs_dir / "credit_score_distribution.png",
        )
        build_fairness_audit_plot(fairness_metrics, outputs_dir / "fairness_audit_urban_rural.html")
        build_fairness_audit_plot_png(fairness_metrics, outputs_dir / "fairness_audit_urban_rural.png")

        summary: dict[str, Any] = {
            "model_used": model_name,
            "total_borrowers": int(len(df)),
            "holdout_borrowers": int(len(eval_df)),
            "discrimination": {
                "roc_auc": round(roc_auc, 4),
                "pr_auc": round(pr_auc, 4),
                "gini": round(gini, 4),
            },
            "portfolio_impact": {
                "approval_cutoff_score": self.cutoff_score,
                "overall_approval_rate_pct": round(100.0 * float(eval_df["approved"].mean()), 2),
                "baseline_default_rate_pct": round(100.0 * baseline_bad_rate, 2),
                "approved_default_rate_pct": round(100.0 * approved_bad_rate, 2),
                "relative_default_reduction_pct": round(default_reduction_pct, 2),
            },
            "top_shap_features": global_shap,
            "fairness_audit": fairness_metrics,
        }

        (outputs_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        md_lines = [
            "# Mobile-Money Behavioral Credit Scoring — Execution Summary",
            "",
            f"- **Model:** `{model_name}` + Isotonic Calibration (0–1000 Scorecard)",
            f"- **Holdout Discrimination:** ROC-AUC = {roc_auc:.4f}, Gini = {gini:.4f}, PR-AUC = {pr_auc:.4f}",
            f"- **Approval Cutoff:** {self.cutoff_score} ({summary['portfolio_impact']['overall_approval_rate_pct']:.1f}% approved)",
            f"- **Default Rate Reduction:** {summary['portfolio_impact']['baseline_default_rate_pct']:.2f}% → {summary['portfolio_impact']['approved_default_rate_pct']:.2f}% ({default_reduction_pct:.1f}% relative reduction)",
            "",
            "## Urban vs. Rural Fairness Audit",
            "",
            "| Cohort | Approval Rate | Equal Opp TPR (Good) | Approved Default Rate | Mean Score |",
            "|---|---:|---:|---:|---:|",
        ]
        for grp in ["urban", "rural"]:
            r = by_region[grp]
            md_lines.append(
                f"| {grp.title()} | {r['approval_rate']:.1%} | {r['equal_opportunity_tpr_good']:.1%} | "
                f"{r['approved_bad_rate']:.1%} | {r['mean_score']:.0f} |"
            )
        md_lines += [
            "",
            f"- **Disparate Impact Ratio:** {di_ratio:.3f} (Four-Fifths Rule ≥ 0.80: `{'PASS' if di_ratio >= 0.80 else 'REVIEW'}`)",
            f"- **Equal Opportunity Gap:** {eo_gap_pp:.2f} percentage points",
            f"- **Sample Adverse-Action Codes Exported:** `outputs/sample_adverse_action_codes.csv` ({len(declined_rows)} declined cases)",
        ]
        (outputs_dir / "summary_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        return summary


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    pipeline = BehavioralCreditPipeline(cutoff_score=560)
    summary = pipeline.run(repo_root / "data", repo_root / "outputs")
    print(json.dumps({
        "model": summary["model_used"],
        "roc_auc": summary["discrimination"]["roc_auc"],
        "default_reduction_pct": summary["portfolio_impact"]["relative_default_reduction_pct"],
        "disparate_impact_ratio": summary["fairness_audit"]["disparate_impact_ratio"],
    }, indent=2))


if __name__ == "__main__":
    main()
