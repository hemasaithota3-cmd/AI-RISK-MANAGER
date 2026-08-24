"""
Production FastAPI server for the Return-Risk Scorer.

Endpoints:
    POST /v1/score  - score a single return-risk request (API-key protected)
    GET  /health    - liveness/readiness probe (unauthenticated, no PII)
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import Depends, FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import Settings, get_settings
from app.model import ModelNotLoadedError, ReturnRiskModel
from app.schemas import HealthResponse, ReturnRiskRequest, ReturnRiskResponse
from app.security import enforce_rate_limit, redact_for_logging, sanitize_numeric_payload, verify_api_key

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("return_risk_scorer.main")

_settings: Settings = get_settings()
_model: ReturnRiskModel = ReturnRiskModel(_settings)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load model artifacts at startup; never crash the process if artifacts
    are missing — /health will simply report model_loaded=False so the
    service can still start (useful before first training run)."""
    try:
        _model.load()
    except FileNotFoundError as exc:
        logger.warning("Model artifacts not available at startup: %s", exc)
    except Exception:
        logger.exception("Unexpected error loading model at startup.")
    yield
    logger.info("Shutting down Return-Risk Scorer.")


app = FastAPI(
    title=_settings.app_name,
    version=_settings.app_version,
    description="AI-powered return-abuse risk scoring service.",
    lifespan=lifespan,
    docs_url="/docs" if _settings.environment != "production" else None,
    redoc_url=None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_settings.cors_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["X-API-KEY", "Content-Type"],
)


@app.middleware("http")
async def limit_request_body_size(request: Request, call_next):
    """Reject oversized request bodies before they reach parsing logic,
    mitigating memory-exhaustion style adversarial payloads."""
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > _settings.max_request_body_bytes:
                return JSONResponse(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    content={"detail": "Request body too large."},
                )
        except ValueError:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"detail": "Malformed Content-Length header."},
            )
    response = await call_next(request)
    return response


def _json_safe_errors(errors: list) -> list:
    """Pydantic/FastAPI validation error dicts can contain a non-serializable
    'ctx.error' exception object. Strip/stringify anything not natively
    JSON-serializable so the response never fails to encode."""
    safe_errors = []
    for err in errors:
        safe_err = dict(err)
        ctx = safe_err.get("ctx")
        if isinstance(ctx, dict) and "error" in ctx:
            safe_err["ctx"] = {**ctx, "error": str(ctx["error"])}
        safe_errors.append(safe_err)
    return safe_errors


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Return clean 422 errors without leaking internal stack traces."""
    safe_errors = _json_safe_errors(exc.errors())
    logger.info("Validation error on %s: %s", request.url.path, safe_errors)
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": "Invalid request payload.", "errors": safe_errors},
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all handler — never leak internal exception details to clients."""
    logger.exception("Unhandled exception on %s", request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An internal error occurred while processing the request."},
    )


@app.get("/health", response_model=HealthResponse, tags=["operations"])
async def health() -> HealthResponse:
    cfg = _model.threshold_config
    return HealthResponse(
        status="ok" if _model.is_loaded else "degraded",
        model_loaded=_model.is_loaded,
        model_version=cfg.model_version if cfg else None,
        optimal_threshold=cfg.optimal_threshold if cfg else None,
    )


@app.post(
    "/v1/score",
    response_model=ReturnRiskResponse,
    tags=["scoring"],
    dependencies=[Depends(enforce_rate_limit)],
)
async def score_return(
    payload: ReturnRiskRequest,
    request: Request,
    api_key: str = Depends(verify_api_key),
) -> ReturnRiskResponse:
    start_time = time.perf_counter()

    if not _model.is_loaded:
        return JSONResponse(  # type: ignore[return-value]
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": "Model is not loaded. Train the model before scoring requests."},
        )

    raw_payload = payload.model_dump()
    sanitized = sanitize_numeric_payload(raw_payload, _settings)
    # Preserve boolean / categorical fields untouched by numeric sanitization.
    sanitized["refund_to_new_payment_method"] = raw_payload["refund_to_new_payment_method"]
    sanitized["is_digital_good"] = raw_payload["is_digital_good"]
    sanitized["days_since_delivery"] = raw_payload["days_since_delivery"]
    sanitized["item_category_risk"] = raw_payload["item_category_risk"]

    try:
        result = _model.score(sanitized)
    except ModelNotLoadedError as exc:
        return JSONResponse(  # type: ignore[return-value]
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": str(exc)},
        )
    except RuntimeError:
        return JSONResponse(  # type: ignore[return-value]
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Scoring failed due to an internal error."},
        )

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    logger.info(
        "Scored order=%s risk_score=%.4f action=%s latency_ms=%.2f payload=%s",
        payload.order_id[:8],
        result["risk_score"],
        result["action"],
        elapsed_ms,
        redact_for_logging(raw_payload),
    )

    return ReturnRiskResponse(order_id=payload.order_id, **result)
