"""
Model loading and inference wrapper.

Encapsulates the trained XGBoost pipeline, the optimal cost-sensitive
decision threshold, and feature-importance metadata used for per-request
risk-factor attribution.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from app.config import Settings
from app.feature_engineering import FEATURE_COLUMNS, compute_single_feature_vector, human_readable_factor
from app.schemas import ActionDecision, RiskFactor, RiskTier

logger = logging.getLogger("return_risk_scorer.model")


@dataclass(frozen=True)
class ThresholdConfig:
    optimal_threshold: float
    low_risk_upper_bound: float
    medium_risk_upper_bound: float
    model_version: str


class ModelNotLoadedError(RuntimeError):
    """Raised when scoring is attempted before the model has been loaded."""


class ReturnRiskModel:
    """Thread-safe-enough wrapper (read-only after load) around the trained
    XGBoost classifier for the FastAPI process."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._pipeline: Optional[Any] = None
        self._threshold_config: Optional[ThresholdConfig] = None
        self._feature_importance: Optional[Dict[str, float]] = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def threshold_config(self) -> Optional[ThresholdConfig]:
        return self._threshold_config

    def load(self) -> None:
        """Load model pipeline, threshold config, and feature importances
        from disk. Raises FileNotFoundError with a clear message if
        artifacts are missing (e.g. before training has been run)."""
        model_path = self._settings.model_path
        threshold_path = self._settings.threshold_config_path
        importance_path = self._settings.feature_importance_path

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model artifact not found at '{model_path}'. "
                "Run scripts/generate_data.py then scripts/train_and_evaluate.py first."
            )
        if not os.path.exists(threshold_path):
            raise FileNotFoundError(
                f"Threshold config not found at '{threshold_path}'. "
                "Run scripts/train_and_evaluate.py first."
            )

        self._pipeline = joblib.load(model_path)

        with open(threshold_path, "r", encoding="utf-8") as fh:
            raw_cfg = json.load(fh)

        self._threshold_config = ThresholdConfig(
            optimal_threshold=float(raw_cfg["optimal_threshold"]),
            low_risk_upper_bound=float(
                raw_cfg.get("low_risk_upper_bound", self._settings.low_risk_upper_bound)
            ),
            medium_risk_upper_bound=float(
                raw_cfg.get("medium_risk_upper_bound", self._settings.medium_risk_upper_bound)
            ),
            model_version=str(raw_cfg.get("model_version", self._settings.app_version)),
        )

        if os.path.exists(importance_path):
            with open(importance_path, "r", encoding="utf-8") as fh:
                self._feature_importance = json.load(fh)
        else:
            self._feature_importance = {}

        self._loaded = True
        logger.info(
            "Model loaded successfully. optimal_threshold=%.4f version=%s",
            self._threshold_config.optimal_threshold,
            self._threshold_config.model_version,
        )

    def _tier_and_action(self, score: float, threshold: float, cfg: ThresholdConfig) -> Tuple[RiskTier, ActionDecision]:
        if score < cfg.low_risk_upper_bound:
            tier = RiskTier.LOW
        elif score < cfg.medium_risk_upper_bound:
            tier = RiskTier.MEDIUM
        else:
            tier = RiskTier.HIGH

        if score >= threshold:
            action = ActionDecision.BLOCK_RETURN
        elif tier == RiskTier.MEDIUM:
            action = ActionDecision.REQUIRE_VERIFICATION
        else:
            action = ActionDecision.AUTO_APPROVE

        return tier, action

    def _top_risk_factors(self, feature_row: pd.Series, top_n: int = 3) -> List[RiskFactor]:
        """Combine global feature importance (from training) with the
        per-request feature magnitude to produce a simple, explainable
        attribution list. This is a lightweight heuristic — not a full
        SHAP explanation — chosen for low-latency production inference."""
        importances = self._feature_importance or {}
        contributions: Dict[str, float] = {}

        for feature_name in FEATURE_COLUMNS:
            global_importance = float(importances.get(feature_name, 0.0))
            local_value = float(feature_row.get(feature_name, 0.0))
            # Normalize local value into a rough [0, 1] activation proxy.
            activation = np.tanh(abs(local_value)) if local_value else 0.0
            contributions[feature_name] = global_importance * (0.25 + activation)

        ranked = sorted(contributions.items(), key=lambda kv: kv[1], reverse=True)[:top_n]

        factors: List[RiskFactor] = []
        for feature_name, contribution in ranked:
            factors.append(
                RiskFactor(
                    feature=feature_name,
                    contribution=round(float(contribution), 6),
                    human_readable=human_readable_factor(feature_name, float(feature_row.get(feature_name, 0.0))),
                )
            )
        return factors

    def score(self, sanitized_payload: Dict[str, Any]) -> Dict[str, Any]:
        """Score a single sanitized payload and return a fully-formed
        response dict (excluding order_id, which the caller attaches)."""
        if not self._loaded or self._pipeline is None or self._threshold_config is None:
            raise ModelNotLoadedError("Model is not loaded. Check /health before calling /v1/score.")

        feature_df = compute_single_feature_vector(sanitized_payload)

        try:
            proba = self._pipeline.predict_proba(feature_df)[:, 1]
        except Exception as exc:  # noqa: BLE001 - defensive, we re-raise a clean error
            logger.exception("Model inference failed.")
            raise RuntimeError("Model inference failed due to an internal error.") from exc

        risk_score = float(np.clip(proba[0], 0.0, 1.0))
        cfg = self._threshold_config
        tier, action = self._tier_and_action(risk_score, cfg.optimal_threshold, cfg)
        top_factors = self._top_risk_factors(feature_df.iloc[0])

        return {
            "risk_score": round(risk_score, 6),
            "decision_threshold": cfg.optimal_threshold,
            "risk_tier": tier,
            "action": action,
            "top_risk_factors": top_factors,
            "model_version": cfg.model_version,
        }
