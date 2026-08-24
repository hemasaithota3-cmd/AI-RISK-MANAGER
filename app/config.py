"""
Application configuration loaded from environment variables / .env file.

All secrets, thresholds, and financial parameters are centralized here so
that no magic numbers are scattered through the codebase.
"""
from __future__ import annotations

from functools import lru_cache
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Strongly-typed application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- API / Service metadata -------------------------------------------------
    app_name: str = Field(default="Return-Risk Scorer", description="Service name")
    app_version: str = Field(default="1.0.0", description="Service version")
    environment: str = Field(default="production", description="Deployment environment")
    log_level: str = Field(default="INFO", description="Logging verbosity")

    # --- Security -----------------------------------------------------------------
    api_keys: List[str] = Field(
        default_factory=lambda: ["CHANGE_ME_DEV_KEY"],
        description="Set of valid API keys allowed to call the scoring endpoint.",
    )
    cors_allowed_origins: List[str] = Field(
        default_factory=lambda: ["http://localhost:3000"],
        description="Strict allow-list of CORS origins.",
    )
    rate_limit_per_minute: int = Field(
        default=120, ge=1, le=100_000, description="Max requests per API key per minute."
    )
    max_request_body_bytes: int = Field(
        default=32_768, ge=256, description="Hard cap on request body size to mitigate DoS."
    )

    # --- Model artifacts ------------------------------------------------------------
    model_dir: str = Field(default="models", description="Directory holding trained artifacts.")
    model_filename: str = Field(default="return_risk_model.joblib")
    threshold_config_filename: str = Field(default="threshold_config.json")
    feature_importance_filename: str = Field(default="feature_importance.json")

    # --- Financial cost parameters (used for threshold optimization + reporting) ---
    false_positive_cost_usd: float = Field(
        default=50.0, ge=0.0, description="Cost of blocking/flagging a legitimate return."
    )
    false_negative_cost_usd: float = Field(
        default=120.0, ge=0.0, description="Cost of missing a fraudulent/abusive return."
    )

    # --- Risk tier boundaries (fallback defaults; optimal threshold overrides these) ---
    low_risk_upper_bound: float = Field(default=0.33, ge=0.0, le=1.0)
    medium_risk_upper_bound: float = Field(default=0.66, ge=0.0, le=1.0)

    # --- Adversarial input clipping bounds ------------------------------------------
    max_account_age_days: int = Field(default=20_000, ge=1)
    max_historical_orders: int = Field(default=100_000, ge=1)
    max_order_amount_usd: float = Field(default=1_000_000.0, ge=0.0)
    max_same_device_accounts: int = Field(default=1_000, ge=0)
    max_address_changes_30d: int = Field(default=1_000, ge=0)

    @field_validator("medium_risk_upper_bound")
    @classmethod
    def _validate_tier_ordering(cls, v: float, info) -> float:
        low = info.data.get("low_risk_upper_bound", 0.33)
        if v <= low:
            raise ValueError("medium_risk_upper_bound must exceed low_risk_upper_bound")
        return v

    @property
    def model_path(self) -> str:
        return f"{self.model_dir}/{self.model_filename}"

    @property
    def threshold_config_path(self) -> str:
        return f"{self.model_dir}/{self.threshold_config_filename}"

    @property
    def feature_importance_path(self) -> str:
        return f"{self.model_dir}/{self.feature_importance_filename}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings accessor — avoids re-parsing env on every call."""
    return Settings()
