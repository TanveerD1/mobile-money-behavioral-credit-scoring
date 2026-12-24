"""Deterministic synthetic generator for 15,000 thin-file mobile-money
borrowers with 90-day pre-loan behavioral cash-flow features.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))


def generate_mobile_money_dataset(n_borrowers: int = 15000, seed: int = 42) -> pd.DataFrame:
    """Generate realistic East African mobile-money borrower profiles and 30-day defaults."""
    rng = np.random.default_rng(seed)
    np.random.seed(seed)

    region_type = rng.choice(["urban", "rural"], size=n_borrowers, p=[0.58, 0.42])
    is_rural = (region_type == "rural").astype(float)

    # 90-day pre-loan behavioral features (subtle realistic urban/rural seasonality shift)
    income_shock_recovery_days = np.round(
        np.clip(rng.gamma(shape=2.6, scale=4.8, size=n_borrowers) + 2.2 * is_rural, 1.0, 60.0),
        1,
    )
    evening_betting_ratio = np.round(
        np.clip(rng.beta(a=1.15, b=8.5, size=n_borrowers) * (1.0 - 0.12 * is_rural), 0.0, 0.85),
        4,
    )
    savings_jar_consistency = np.round(
        np.clip(rng.beta(a=2.8, b=2.3, size=n_borrowers), 0.0, 1.0),
        4,
    )
    peer_transfer_reciprocity_index = np.round(
        np.clip(rng.beta(a=3.1, b=2.4, size=n_borrowers) + 0.04 * is_rural, 0.0, 1.0),
        4,
    )
    utility_bill_punctuality = np.round(
        np.clip(rng.beta(a=3.4, b=1.9, size=n_borrowers) - 0.03 * is_rural, 0.0, 1.0),
        4,
    )
    airtime_topup_cv = np.round(
        np.clip(rng.lognormal(mean=-0.55, sigma=0.45, size=n_borrowers), 0.08, 3.2),
        3,
    )
    avg_monthly_inflow_usd = np.round(
        np.clip(
            rng.lognormal(mean=np.log(245) - 0.24 * is_rural, sigma=0.52, size=n_borrowers),
            35.0,
            2400.0,
        ),
        2,
    )
    loan_amount_usd = np.round(
        np.clip(avg_monthly_inflow_usd * rng.uniform(0.22, 0.78, size=n_borrowers), 15.0, 600.0),
        2,
    )

    # Latent repayment risk logit (notice: region_type has minimal direct effect;
    # behavior drives creditworthiness rather than geography)
    pd_logit = (
        -0.55
        + 0.082 * income_shock_recovery_days
        + 5.20 * evening_betting_ratio
        - 2.65 * savings_jar_consistency
        - 1.85 * peer_transfer_reciprocity_index
        - 2.30 * utility_bill_punctuality
        + 0.65 * airtime_topup_cv
        + 0.04 * is_rural
    )
    default_prob = sigmoid(pd_logit)
    loan_default_30d = rng.binomial(1, default_prob)

    return pd.DataFrame({
        "borrower_id": [f"MM_{i:06d}" for i in range(1, n_borrowers + 1)],
        "region_type": region_type,
        "income_shock_recovery_days": income_shock_recovery_days,
        "evening_betting_ratio": evening_betting_ratio,
        "savings_jar_consistency": savings_jar_consistency,
        "peer_transfer_reciprocity_index": peer_transfer_reciprocity_index,
        "utility_bill_punctuality": utility_bill_punctuality,
        "airtime_topup_cv": airtime_topup_cv,
        "avg_monthly_inflow_usd": avg_monthly_inflow_usd,
        "loan_amount_usd": loan_amount_usd,
        "loan_default_30d": loan_default_30d,
    })


def main() -> None:
    data_dir = Path(__file__).resolve().parent
    data_dir.mkdir(parents=True, exist_ok=True)

    df = generate_mobile_money_dataset(n_borrowers=15000, seed=42)
    out_path = data_dir / "mobile_money_borrowers.csv"
    df.to_csv(out_path, index=False)

    print(f"Saved {len(df):,} borrowers to {out_path}")
    print(f"Default rate overall: {df['loan_default_30d'].mean():.3%}")
    print(df.groupby("region_type")["loan_default_30d"].mean().to_string())


if __name__ == "__main__":
    main()
