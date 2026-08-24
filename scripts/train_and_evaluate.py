"""
Train an XGBoost return-risk classifier, perform a cost-sensitive decision
threshold sweep, and export production artifacts to models/.

Usage:
    python scripts/train_and_evaluate.py \
        --data data/transactions.csv \
        --model-dir models \
        --fp-cost 50 --fn-cost 120
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.feature_engineering import FEATURE_COLUMNS, compute_features  # noqa: E402

MODEL_VERSION = "1.0.0"


def load_dataset(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Run scripts/generate_data.py first."
        )
    return pd.read_csv(path)


def build_pipeline(scale_pos_weight: float) -> Pipeline:
    """Standardize numeric features then feed a class-imbalance-aware
    XGBoost classifier. Wrapped in a single sklearn Pipeline so that a
    single joblib artifact fully captures the inference contract."""
    xgb = XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=3,
        reg_lambda=1.5,
        reg_alpha=0.1,
        objective="binary:logistic",
        eval_metric="aucpr",
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("xgb", xgb),
        ]
    )


def sweep_optimal_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    fp_cost: float,
    fn_cost: float,
) -> Tuple[float, Dict[str, float]]:
    """Sweep thresholds from 0.05 to 0.95 (step 0.01) and return the
    threshold minimizing total financial cost = FP*fp_cost + FN*fn_cost."""
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    best_threshold = 0.5
    best_cost = float("inf")
    sweep_records = []

    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        total_cost = (fp * fp_cost) + (fn * fn_cost)
        sweep_records.append(
            {"threshold": float(threshold), "fp": int(fp), "fn": int(fn), "total_cost": float(total_cost)}
        )
        if total_cost < best_cost:
            best_cost = total_cost
            best_threshold = float(threshold)

    return best_threshold, {"best_cost": best_cost, "sweep": sweep_records}


def compute_baseline_cost(y_true: np.ndarray, fp_cost: float, fn_cost: float) -> float:
    """Zero-defense baseline: approve every return (no FPs, every actual
    abusive return becomes a false negative)."""
    n_positive = int(y_true.sum())
    return n_positive * fn_cost


def evaluate_at_threshold(y_true: np.ndarray, y_proba: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
    }


def extract_feature_importance(pipeline: Pipeline) -> Dict[str, float]:
    xgb_model = pipeline.named_steps["xgb"]
    importances = xgb_model.feature_importances_
    total = float(np.sum(importances)) or 1.0
    return {
        feature: float(importance) / total
        for feature, importance in zip(FEATURE_COLUMNS, importances)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the Return-Risk Scorer model.")
    parser.add_argument("--data", type=str, default="data/transactions.csv")
    parser.add_argument("--model-dir", type=str, default="models")
    parser.add_argument("--fp-cost", type=float, default=50.0, help="Cost of a false positive (USD).")
    parser.add_argument("--fn-cost", type=float, default=120.0, help="Cost of a false negative (USD).")
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.model_dir, exist_ok=True)

    print(f"Loading dataset from {args.data} ...")
    raw_df = load_dataset(args.data)

    X_raw = raw_df.drop(columns=["is_abusive_return", "order_id"])
    y = raw_df["is_abusive_return"].astype(int).values

    print("Computing features ...")
    X = compute_features(X_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )
    print(f"Train size: {len(X_train):,} | Test size: {len(X_test):,}")
    print(f"Train positive rate: {y_train.mean():.2%} | Test positive rate: {y_test.mean():.2%}")

    n_negative = int((y_train == 0).sum())
    n_positive = int((y_train == 1).sum())
    scale_pos_weight = n_negative / max(n_positive, 1)
    print(f"Computed scale_pos_weight = {scale_pos_weight:.3f}")

    print("Training XGBoost pipeline ...")
    pipeline = build_pipeline(scale_pos_weight)
    pipeline.fit(X_train, y_train)

    y_proba_test = pipeline.predict_proba(X_test)[:, 1]

    print("Sweeping cost-sensitive decision thresholds (0.05 -> 0.95, step 0.01) ...")
    optimal_threshold, sweep_info = sweep_optimal_threshold(
        y_test, y_proba_test, args.fp_cost, args.fn_cost
    )
    print(f"Optimal threshold: {optimal_threshold:.2f} (total cost = ${sweep_info['best_cost']:,.2f})")

    metrics = evaluate_at_threshold(y_test, y_proba_test, optimal_threshold)
    baseline_cost = compute_baseline_cost(y_test, args.fp_cost, args.fn_cost)
    net_savings = baseline_cost - sweep_info["best_cost"]

    print("\n=== Evaluation Metrics @ Optimal Threshold ===")
    print(f"Precision:        {metrics['precision']:.4f}")
    print(f"Recall:           {metrics['recall']:.4f}")
    print(f"F1-score:         {metrics['f1_score']:.4f}")
    print(f"ROC-AUC:          {metrics['roc_auc']:.4f}")
    print(f"PR-AUC:           {metrics['pr_auc']:.4f}")
    print("Confusion Matrix:")
    print(f"  TP={metrics['true_positives']}  FP={metrics['false_positives']}")
    print(f"  FN={metrics['false_negatives']}  TN={metrics['true_negatives']}")
    print(f"\nZero-defense baseline cost: ${baseline_cost:,.2f}")
    print(f"Model total cost @ optimal threshold: ${sweep_info['best_cost']:,.2f}")
    print(f"Net dollar savings vs. baseline: ${net_savings:,.2f}")

    feature_importance = extract_feature_importance(pipeline)
    print("\n=== Feature Importance ===")
    for feature, importance in sorted(feature_importance.items(), key=lambda kv: kv[1], reverse=True):
        print(f"  {feature:<28s} {importance:.4f}")

    model_path = os.path.join(args.model_dir, "return_risk_model.joblib")
    threshold_path = os.path.join(args.model_dir, "threshold_config.json")
    importance_path = os.path.join(args.model_dir, "feature_importance.json")
    metrics_path = os.path.join(args.model_dir, "evaluation_metrics.json")

    joblib.dump(pipeline, model_path)

    threshold_config = {
        "optimal_threshold": optimal_threshold,
        "low_risk_upper_bound": round(max(optimal_threshold - 0.30, 0.05), 2),
        "medium_risk_upper_bound": round(min(optimal_threshold + 0.05, 0.95), 2),
        "model_version": MODEL_VERSION,
        "fp_cost_usd": args.fp_cost,
        "fn_cost_usd": args.fn_cost,
    }
    with open(threshold_path, "w", encoding="utf-8") as fh:
        json.dump(threshold_config, fh, indent=2)

    with open(importance_path, "w", encoding="utf-8") as fh:
        json.dump(feature_importance, fh, indent=2)

    full_report = {
        "metrics": metrics,
        "baseline_cost_usd": baseline_cost,
        "optimized_cost_usd": sweep_info["best_cost"],
        "net_savings_usd": net_savings,
        "optimal_threshold": optimal_threshold,
        "threshold_sweep": sweep_info["sweep"],
    }
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(full_report, fh, indent=2)

    print(f"\nArtifacts saved:")
    print(f"  Model:              {model_path}")
    print(f"  Threshold config:   {threshold_path}")
    print(f"  Feature importance: {importance_path}")
    print(f"  Full metrics report:{metrics_path}")


if __name__ == "__main__":
    main()
