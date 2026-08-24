"""
Security utilities: API key authentication, rate limiting, and defensive
input sanitization against adversarial payloads.
"""
from __future__ import annotations

import hmac
import logging
import time
from collections import defaultdict, deque
from typing import Deque, Dict

from fastapi import Depends, Header, HTTPException, Request, status

from app.config import Settings, get_settings

logger = logging.getLogger("return_risk_scorer.security")


def _constant_time_key_match(candidate: str, valid_keys: list[str]) -> bool:
    """Compare candidate key against all valid keys using constant-time comparison
    to mitigate timing-attack based key enumeration."""
    matched = False
    for valid_key in valid_keys:
        if hmac.compare_digest(candidate, valid_key):
            matched = True
    return matched


async def verify_api_key(
    x_api_key: str = Header(default="", alias="X-API-KEY"),
    settings: Settings = Depends(get_settings),
) -> str:
    """FastAPI dependency enforcing presence of a valid API key header."""
    if not x_api_key or not isinstance(x_api_key, str):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-KEY header.",
        )

    if len(x_api_key) > 512:
        # Reject oversized header values outright (defense against buffer abuse).
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
        )

    if not _constant_time_key_match(x_api_key, settings.api_keys):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
        )
    return x_api_key


class SlidingWindowRateLimiter:
    """Simple in-memory sliding-window rate limiter keyed by API key.

    For multi-instance deployments this should be backed by Redis; the
    interface is intentionally small so that swap is trivial.
    """

    def __init__(self, limit_per_minute: int) -> None:
        self.limit_per_minute = limit_per_minute
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)

    def check(self, key: str) -> bool:
        now = time.monotonic()
        window_start = now - 60.0
        hits = self._hits[key]

        while hits and hits[0] < window_start:
            hits.popleft()

        if len(hits) >= self.limit_per_minute:
            return False

        hits.append(now)
        return True


_rate_limiter: SlidingWindowRateLimiter | None = None


def get_rate_limiter() -> SlidingWindowRateLimiter:
    global _rate_limiter
    if _rate_limiter is None:
        settings = get_settings()
        _rate_limiter = SlidingWindowRateLimiter(settings.rate_limit_per_minute)
    return _rate_limiter


async def enforce_rate_limit(request: Request, x_api_key: str = Header(default="", alias="X-API-KEY")) -> None:
    limiter = get_rate_limiter()
    identity = x_api_key or (request.client.host if request.client else "unknown")
    if not limiter.check(identity):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please retry later.",
        )


def clip(value: float, lower: float, upper: float) -> float:
    """Hard-clip a numeric value into [lower, upper] to prevent overflow /
    underflow style adversarial inputs from propagating into feature math."""
    if value != value:  # NaN check without importing math
        return lower
    return max(lower, min(upper, value))


def sanitize_numeric_payload(payload: dict, settings: Settings) -> dict:
    """Defense-in-depth clipping applied after Pydantic validation, in case
    bounds are ever loosened upstream. Ensures no single field can be used
    to induce overflow in downstream vectorized math (e.g. exp/log)."""
    sanitized = dict(payload)
    sanitized["account_age_days"] = clip(
        float(payload["account_age_days"]), 0.0, float(settings.max_account_age_days)
    )
    sanitized["historical_orders"] = clip(
        float(payload["historical_orders"]), 0.0, float(settings.max_historical_orders)
    )
    sanitized["past_returns"] = clip(
        float(payload["past_returns"]), 0.0, float(payload["historical_orders"])
    )
    sanitized["order_amount"] = clip(
        float(payload["order_amount"]), 0.0, float(settings.max_order_amount_usd)
    )
    sanitized["same_device_accounts"] = clip(
        float(payload["same_device_accounts"]), 0.0, float(settings.max_same_device_accounts)
    )
    sanitized["address_changes_30d"] = clip(
        float(payload["address_changes_30d"]), 0.0, float(settings.max_address_changes_30d)
    )
    return sanitized


def redact_for_logging(payload: dict) -> dict:
    """Return a copy of the payload safe to write to logs (no raw order IDs
    beyond a short prefix, to reduce PII/log-injection surface)."""
    redacted = dict(payload)
    order_id = str(redacted.get("order_id", ""))
    if order_id:
        redacted["order_id"] = order_id[:8] + ("..." if len(order_id) > 8 else "")
    return redacted
