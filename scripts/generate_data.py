"""
Generate a realistic synthetic dataset of e-commerce return transactions
with an approximately 10% positive (abusive-return) rate.

Usage:
    python scripts/generate_data.py --n-samples 10000 --output data/transactions.csv
"""
from __future__ import annotations

import argparse
import os
from typing import Tuple

import numpy as np
import pandas as pd

RANDOM_SEED = 42


def _generate_legitimate_customers(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Simulate normal, low-risk customer behavior, with a noisy minority
    tail that overlaps the abusive-customer distribution (new-but-honest
    shoppers, occasional bulk-size returns, shared family devices) so the
    resulting dataset is realistically imperfect rather than trivially
    separable."""
    account_age_days = rng.gamma(shape=3.0, scale=140.0, size=n).clip(0, 20_000).astype(int)
    historical_orders = (rng.gamma(shape=2.2, scale=3.5, size=n) + 1).clip(1, 2000).astype(int)
    # Legitimate customers return a small, believable fraction of orders,
    # but with a heavier tail (occasional high-return honest shoppers).
    return_rate = rng.beta(a=1.3, b=9.0, size=n)
    past_returns = np.minimum(
        (return_rate * historical_orders).astype(int), historical_orders
    )
    order_amount = rng.lognormal(mean=3.7, sigma=1.0, size=n).clip(1.0, 6000.0)
    item_category_risk = rng.beta(a=2.2, b=5.0, size=n)
    same_device_accounts = rng.poisson(lam=1.3, size=n).clip(1, 20)
    address_changes_30d = rng.poisson(lam=0.35, size=n).clip(0, 12)
    days_since_delivery = rng.exponential(scale=14.0, size=n).clip(0, 365).astype(int)
    refund_to_new_payment_method = rng.binomial(1, 0.06, size=n)
    is_digital_good = rng.binomial(1, 0.10, size=n)

    labels = np.zeros(n, dtype=int)

    return pd.DataFrame(
        {
            "account_age_days": account_age_days,
            "historical_orders": historical_orders,
            "past_returns": past_returns,
            "order_amount": order_amount.round(2),
            "item_category_risk": item_category_risk.round(4),
            "same_device_accounts": same_device_accounts,
            "address_changes_30d": address_changes_30d,
            "days_since_delivery": days_since_delivery,
            "refund_to_new_payment_method": refund_to_new_payment_method,
            "is_digital_good": is_digital_good,
            "is_abusive_return": labels,
        }
    )


def _generate_abusive_customers(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Simulate return-abuse patterns: new accounts, high return velocity,
    device/identity clustering, and rapid address churn (wardrobing,
    friendly fraud, refund-to-different-account schemes). Distributions are
    deliberately overlapped with the legitimate population — real abuse
    signals are noisy and probabilistic, not perfectly separable."""
    account_age_days = rng.gamma(shape=1.6, scale=55.0, size=n).clip(0, 3000).astype(int)
    historical_orders = (rng.gamma(shape=1.8, scale=3.2, size=n) + 1).clip(1, 300).astype(int)
    return_rate = rng.beta(a=4.0, b=2.5, size=n)  # elevated but overlapping return velocity
    past_returns = np.minimum(
        np.ceil(return_rate * historical_orders).astype(int), historical_orders
    )
    order_amount = rng.lognormal(mean=4.1, sigma=1.15, size=n).clip(5.0, 20000.0)
    item_category_risk = rng.beta(a=4.5, b=2.8, size=n)  # elevated but overlapping category risk
    same_device_accounts = rng.poisson(lam=3.0, size=n).clip(1, 60)
    address_changes_30d = rng.poisson(lam=1.6, size=n).clip(0, 30)
    days_since_delivery = rng.exponential(scale=6.0, size=n).clip(0, 120).astype(int)
    refund_to_new_payment_method = rng.binomial(1, 0.32, size=n)
    is_digital_good = rng.binomial(1, 0.20, size=n)

    labels = np.ones(n, dtype=int)

    return pd.DataFrame(
        {
            "account_age_days": account_age_days,
            "historical_orders": historical_orders,
            "past_returns": past_returns,
            "order_amount": order_amount.round(2),
            "item_category_risk": item_category_risk.round(4),
            "same_device_accounts": same_device_accounts,
            "address_changes_30d": address_changes_30d,
            "days_since_delivery": days_since_delivery,
            "refund_to_new_payment_method": refund_to_new_payment_method,
            "is_digital_good": is_digital_good,
            "is_abusive_return": labels,
        }
    )


def generate_dataset(n_samples: int, positive_rate: float, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_positive = int(round(n_samples * positive_rate))
    n_negative = n_samples - n_positive

    legit_df = _generate_legitimate_customers(n_negative, rng)
    abuse_df = _generate_abusive_customers(n_positive, rng)

    df = pd.concat([legit_df, abuse_df], ignore_index=True)
    df["order_id"] = [f"ORD-{i:07d}" for i in range(1, len(df) + 1)]

    # Shuffle rows so labels aren't block-ordered.
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Inject a small amount of realistic label noise (~2%): ambiguous cases
    # such as goodwill-flagged legitimate returns or under-detected abuse
    # that a real labeling process would occasionally get wrong.
    flip_mask = rng.random(len(df)) < 0.02
    df.loc[flip_mask, "is_abusive_return"] = 1 - df.loc[flip_mask, "is_abusive_return"]

    # Reorder columns for readability.
    column_order = [
        "order_id",
        "account_age_days",
        "historical_orders",
        "past_returns",
        "order_amount",
        "item_category_risk",
        "same_device_accounts",
        "address_changes_30d",
        "days_since_delivery",
        "refund_to_new_payment_method",
        "is_digital_good",
        "is_abusive_return",
    ]
    return df[column_order]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic return-risk dataset.")
    parser.add_argument("--n-samples", type=int, default=10_000)
    parser.add_argument("--positive-rate", type=float, default=0.10)
    parser.add_argument("--output", type=str, default="data/transactions.csv")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    if not 0.0 < args.positive_rate < 1.0:
        raise ValueError("--positive-rate must be strictly between 0 and 1.")

    df = generate_dataset(args.n_samples, args.positive_rate, args.seed)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    df.to_csv(args.output, index=False)

    print(f"Generated {len(df):,} samples -> {args.output}")
    print(f"Positive (abusive) rate: {df['is_abusive_return'].mean():.2%}")
    print(df.describe(include='all').transpose())


if __name__ == "__main__":
    main()
