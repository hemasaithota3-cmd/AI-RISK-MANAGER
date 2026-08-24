"""
Pydantic request/response schemas.

These models are the first line of defense against malformed or adversarial
input: every numeric field is range-constrained, and cross-field logical
consistency (e.g. past_returns <= historical_orders) is enforced via
model-level validators.
"""
from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, model_validator


class RiskTier(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class ActionDecision(str, Enum):
    AUTO_APPROVE = "AUTO_APPROVE"
    REQUIRE_VERIFICATION = "REQUIRE_VERIFICATION"
    BLOCK_RETURN = "BLOCK_RETURN"


class ReturnRiskRequest(BaseModel):
    """Raw transaction/customer payload submitted for scoring."""

    model_config = {"extra": "forbid"}  # reject unknown fields outright

    order_id: str = Field(
        ..., min_length=1, max_length=128, description="Merchant order identifier."
    )
    account_age_days: int = Field(
        ..., ge=0, le=50_000, description="Age of the customer account, in days."
    )
    historical_orders: int = Field(
        ..., ge=0, le=1_000_000, description="Total number of prior completed orders."
    )
    past_returns: int = Field(
        ..., ge=0, le=1_000_000, description="Total number of prior returns filed."
    )
    order_amount: float = Field(
        ..., ge=0.0, le=10_000_000.0, description="Monetary value of the current order (USD)."
    )
    item_category_risk: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Pre-computed category-level abuse propensity, 0 (low) to 1 (high).",
    )
    same_device_accounts: int = Field(
        ...,
        ge=0,
        le=10_000,
        description="Number of distinct accounts observed on this device fingerprint.",
    )
    address_changes_30d: int = Field(
        ..., ge=0, le=1_000, description="Shipping/billing address changes in the last 30 days."
    )
    days_since_delivery: int = Field(
        ..., ge=0, le=3650, description="Days elapsed between delivery and return request."
    )
    refund_to_new_payment_method: bool = Field(
        default=False, description="True if refund destination differs from original payment method."
    )
    is_digital_good: bool = Field(
        default=False, description="True if the item is a non-physical / digital good."
    )

    @model_validator(mode="after")
    def _validate_logical_consistency(self) -> "ReturnRiskRequest":
        if self.past_returns > self.historical_orders:
            raise ValueError(
                "past_returns cannot exceed historical_orders: "
                f"got past_returns={self.past_returns}, historical_orders={self.historical_orders}"
            )
        return self


class RiskFactor(BaseModel):
    feature: str
    contribution: float
    human_readable: str


class ReturnRiskResponse(BaseModel):
    order_id: str
    risk_score: float = Field(..., ge=0.0, le=1.0)
    decision_threshold: float = Field(..., ge=0.0, le=1.0)
    risk_tier: RiskTier
    action: ActionDecision
    top_risk_factors: List[RiskFactor]
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: Optional[str] = None
    optimal_threshold: Optional[float] = None
