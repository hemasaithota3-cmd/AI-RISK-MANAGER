"""
Feature engineering: transforms raw (sanitized) transaction payloads into the
exact numeric feature vector consumed by the XGBoost model.

The same functions are used at both training time (scripts/train_and_evaluate.py)
and inference time (app/model.py) to guarantee train/serve parity.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

# Canonical, ordered list of model input features. Order matters: it must
# match the column order used during training.
FEATURE_COLUMNS: List[str] = [
    "account_age_log",
    "return_velocity",
    "risk_amount_interaction",
    "identity_risk_multiplier",
    "order_amount_log",
    "days_since_delivery",
    "refund_to_new_payment_method",
    "is_digital_good",
    "historical_orders_log",
]

EPSILON: float = 1e-9


def _safe_log1p(series: pd.Series) -> pd.Series:
    """Numerically-safe log(1+x), clipping negatives to 0 to avoid NaN/-inf
    propagation from adversarial or malformed inputs."""
    clipped = series.clip(lower=0.0)
    return np.log1p(clipped)


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized feature computation over a DataFrame of raw fields.

    Expected input columns:
        account_age_days, historical_orders, past_returns, order_amount,
        item_category_risk, same_device_accounts, address_changes_30d,
        days_since_delivery, refund_to_new_payment_method, is_digital_good
    """
    out = pd.DataFrame(index=df.index)

    # Account age decay: ln(1 + account_age_days)
    out["account_age_log"] = _safe_log1p(df["account_age_days"].astype(float))

    # Return velocity: past_returns / max(historical_orders, 1)
    denom = df["historical_orders"].astype(float).clip(lower=1.0)
    numer = df["past_returns"].astype(float).clip(lower=0.0)
    out["return_velocity"] = (numer / denom).clip(lower=0.0, upper=1.0)

    # Risk score interaction: order_amount * item_category_risk
    out["risk_amount_interaction"] = (
        df["order_amount"].astype(float).clip(lower=0.0)
        * df["item_category_risk"].astype(float).clip(lower=0.0, upper=1.0)
    )

    # Identity risk multiplier: same_device_accounts * address_changes_30d
    out["identity_risk_multiplier"] = (
        df["same_device_accounts"].astype(float).clip(lower=0.0)
        * df["address_changes_30d"].astype(float).clip(lower=0.0)
    )

    # Auxiliary signals
    out["order_amount_log"] = _safe_log1p(df["order_amount"].astype(float))
    out["days_since_delivery"] = df["days_since_delivery"].astype(float).clip(lower=0.0, upper=3650.0)
    out["refund_to_new_payment_method"] = df["refund_to_new_payment_method"].astype(int)
    out["is_digital_good"] = df["is_digital_good"].astype(int)
    out["historical_orders_log"] = _safe_log1p(df["historical_orders"].astype(float))

    # Final defensive pass: replace any residual inf/-inf/NaN with 0.0
    out = out.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return out[FEATURE_COLUMNS]


def compute_single_feature_vector(payload: Dict) -> pd.DataFrame:
    """Convenience wrapper for scoring a single request payload."""
    df = pd.DataFrame([payload])
    return compute_features(df)


def human_readable_factor(feature_name: str, feature_value: float) -> str:
    """Map a raw feature name + value to a human-readable risk explanation
    string used in the API response's top_risk_factors attribution."""
    explanations = {
        "account_age_log": f"Account age signal (log-scaled: {feature_value:.2f})",
        "return_velocity": f"High historical return rate ({feature_value:.1%} of past orders)",
        "risk_amount_interaction": f"High-value order in a high-risk category (score {feature_value:.2f})",
        "identity_risk_multiplier": f"Shared device with recent address changes (index {feature_value:.2f})",
        "order_amount_log": f"Order amount magnitude (log-scaled: {feature_value:.2f})",
        "days_since_delivery": f"Return filed {feature_value:.0f} days after delivery",
        "refund_to_new_payment_method": "Refund requested to a different payment method than original",
        "is_digital_good": "Item is a digital / non-physical good",
        "historical_orders_log": f"Order history depth (log-scaled: {feature_value:.2f})",
    }
    return explanations.get(feature_name, f"{feature_name}={feature_value:.3f}")
