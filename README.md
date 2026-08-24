# Return-Risk Scorer

Production-grade AI service that scores e-commerce return requests for abuse
risk (wardrobing, refund fraud, friendly fraud, serial return abuse) using a
cost-sensitive XGBoost model, and exposes the result over a secured FastAPI
endpoint.

## Features

- **Cost-sensitive threshold optimization** — the decision threshold is
  chosen by sweeping 0.05–0.95 to minimize `(FP × $50) + (FN × $120)`, not by
  maximizing raw accuracy.
- **Adversarial-input hardening** — Pydantic field constraints, cross-field
  logical validation (`past_returns <= historical_orders`), numeric clipping,
  and a request body size cap.
- **API-key auth + rate limiting** — constant-time key comparison and an
  in-memory sliding-window limiter (swap for Redis in multi-instance deploys).
- **Explainable scoring** — every response includes `top_risk_factors` derived
  from XGBoost feature importance combined with the specific request's
  feature activations.
- **Non-root, multi-stage Docker image** running under Gunicorn + Uvicorn
  workers.

## 1. Local setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Generate synthetic training data

```bash
python scripts/generate_data.py --n-samples 10000 --positive-rate 0.10 --output data/transactions.csv
```

This creates `data/transactions.csv` with ~10,000 rows and an ~10% abusive-return
rate, modeling realistic legitimate vs. abusive customer behavior patterns.

## 3. Train and evaluate the model

```bash
python scripts/train_and_evaluate.py \
    --data data/transactions.csv \
    --model-dir models \
    --fp-cost 50 \
    --fn-cost 120
```

This will:

1. Compute engineered features (log-scaled account age, return velocity,
   risk × amount interaction, identity risk multiplier, etc.).
2. Train an XGBoost classifier with `scale_pos_weight` for class imbalance.
3. Sweep decision thresholds from 0.05 to 0.95 (step 0.01) on a stratified
   20% holdout set to find the cost-minimizing threshold.
4. Print Precision, Recall, F1, ROC-AUC, PR-AUC, the confusion matrix, and
   net dollar savings vs. a zero-defense (approve-everything) baseline.
5. Save `models/return_risk_model.joblib`, `models/threshold_config.json`,
   `models/feature_importance.json`, and `models/evaluation_metrics.json`.

## 4. Run the API locally

```bash
export API_KEYS='["your-dev-key-here"]'
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Check health:

```bash
curl http://localhost:8000/health
```

Score a return:

```bash
curl -X POST http://localhost:8000/v1/score \
  -H "Content-Type: application/json" \
  -H "X-API-KEY: your-dev-key-here" \
  -d '{
    "order_id": "ORD-0000123",
    "account_age_days": 12,
    "historical_orders": 3,
    "past_returns": 2,
    "order_amount": 899.99,
    "item_category_risk": 0.82,
    "same_device_accounts": 6,
    "address_changes_30d": 3,
    "days_since_delivery": 1,
    "refund_to_new_payment_method": true,
    "is_digital_good": false
  }'
```

Example response:

```json
{
  "order_id": "ORD-0000123",
  "risk_score": 0.913,
  "decision_threshold": 0.42,
  "risk_tier": "HIGH",
  "action": "BLOCK_RETURN",
  "top_risk_factors": [
    {"feature": "return_velocity", "contribution": 0.31, "human_readable": "High historical return rate (66.7% of past orders)"},
    {"feature": "identity_risk_multiplier", "contribution": 0.22, "human_readable": "Shared device with recent address changes (index 18.00)"},
    {"feature": "account_age_log", "contribution": 0.14, "human_readable": "Account age signal (log-scaled: 2.56)"}
  ],
  "model_version": "1.0.0"
}
```

## 5. Run tests

```bash
pip install pytest httpx
pytest -q
```

(Add test files under a `tests/` directory as your suite grows — the FastAPI
app in `app/main.py` is fully importable via `from app.main import app` for
use with `httpx.AsyncClient` / `TestClient`.)

## 6. Run via Docker

```bash
# Train first so models/ is populated (mounted as a volume into the container)
python scripts/generate_data.py
python scripts/train_and_evaluate.py

# Build and run
export RETURN_RISK_API_KEY="your-prod-key-here"
docker compose up --build -d

curl http://localhost:8000/health
```

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `API_KEYS` | `["CHANGE_ME_DEV_KEY"]` | JSON array of valid API keys |
| `CORS_ALLOWED_ORIGINS` | `["http://localhost:3000"]` | JSON array of allowed CORS origins |
| `RATE_LIMIT_PER_MINUTE` | `120` | Per-key sliding-window rate limit |
| `MAX_REQUEST_BODY_BYTES` | `32768` | Hard cap on request body size |
| `MODEL_DIR` | `models` | Directory containing trained artifacts |
| `FALSE_POSITIVE_COST_USD` | `50.0` | Cost of blocking a legitimate return |
| `FALSE_NEGATIVE_COST_USD` | `120.0` | Cost of missing an abusive return |

## Project structure

```
return_risk_scorer/
├── app/
│   ├── __init__.py
│   ├── config.py               # Pydantic settings
│   ├── schemas.py               # Request/response models + validation
│   ├── security.py              # API-key auth, rate limiting, sanitization
│   ├── feature_engineering.py   # Raw payload -> numeric feature vector
│   ├── model.py                 # Model loading + scoring wrapper
│   └── main.py                  # FastAPI app
├── scripts/
│   ├── generate_data.py         # Synthetic dataset generator
│   └── train_and_evaluate.py    # Training + cost-sensitive threshold sweep
├── data/                        # Generated datasets (gitignored contents)
├── models/                      # Trained artifacts (gitignored contents)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```
