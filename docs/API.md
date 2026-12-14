# FraudShield API reference

Base URL: `https://fraudshield-nine.vercel.app` (local: `http://localhost:8000`)
Interactive docs: [`/api/docs`](https://fraudshield-nine.vercel.app/api/docs) (Swagger UI) · [`/api/redoc`](https://fraudshield-nine.vercel.app/api/redoc) · OpenAPI JSON: `/api/openapi.json`

All requests and responses are JSON. No API key is needed for the demo deployment.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/predict` | Score one transaction |
| `POST` | `/api/predict/batch` | Score up to 1,000 transactions |
| `GET` | `/api/health` | Liveness and model readiness |
| `GET` | `/api/model` | Model card: version, threshold, test metrics, feature importance |
| `GET` | `/api/monitoring` | Live traffic, latency, decisions, errors, drift |
| `GET` | `/api/schema` | Required input fields and batch limit |

## The transaction object

| Field | Type | Required | Rules |
|---|---|---|---|
| `V1` … `V28` | number | yes | Finite. PCA components released by the card issuer. |
| `Amount` | number | yes | EUR, `0 ≤ Amount ≤ 1,000,000` |
| `txn_id` | string | no | ≤ 64 chars, echoed back so you can join results |

Unknown fields are ignored.

## `POST /api/predict`

**Request**

```json
{
  "txn_id": "T251478",
  "Amount": 0.77,
  "V1": -1.067713, "V2": 5.262312, "V3": -8.438567, "...": "...", "V28": 0.3141
}
```

**Response `200`**

```json
{
  "txn_id": "T251478",
  "fraud_probability": 0.990997,
  "decision": "BLOCK",
  "risk_level": "high",
  "threshold": 0.5,
  "top_factors": [
    {"feature": "V17", "value": -1.8799, "impact": 3.2209, "direction": "raises risk"},
    {"feature": "V14", "value": -12.0438, "impact": 2.8531, "direction": "raises risk"},
    {"feature": "V12", "value": -5.6404, "impact": 1.2438, "direction": "raises risk"},
    {"feature": "V10", "value": -5.1728, "impact": 0.9931, "direction": "raises risk"}
  ],
  "warnings": ["Unusual values (outside 99.8% of training data): V4, V9, V11, V14. Extreme values are common in fraud, but treat the exact score with care."],
  "model_version": "1.0.0",
  "latency_ms": 2.41,
  "request_id": "b3e2a131c0b2"
}
```

| Field | Meaning |
|---|---|
| `fraud_probability` | Model probability that the transaction is fraud (0–1) |
| `decision` | `APPROVE` if p < threshold · `REVIEW` if threshold ≤ p < 0.9 (send to an analyst or step-up authentication such as OTP) · `BLOCK` if p ≥ 0.9 |
| `threshold` | Cost-optimal threshold chosen on the validation period (minimises missed fraud € + €5 per review) |
| `risk_level` | `low` < 0.1 ≤ `medium` < 0.5 ≤ `high` |
| `top_factors` | Up to 4 features with the largest contribution to the log-odds for **this** transaction (path attribution over all 336 trees). Positive `impact` raises risk. |
| `warnings` | Present when inputs fall outside the training range |
| `latency_ms` | Model compute time on the server |
| `request_id` | Also in the `X-Request-ID` header. Quote it when reporting problems. |

## `POST /api/predict/batch`

```json
{ "transactions": [ {transaction}, {transaction}, ... ] }
```

1 to 1,000 transactions. Response:

```json
{
  "model_version": "1.0.0",
  "count": 1000,
  "summary": {"APPROVE": 971, "REVIEW": 6, "BLOCK": 23, "flagged_amount_eur": 3191.86},
  "results": [ {prediction without model_version/latency/request_id}, ... ],
  "latency_ms": 41.7,
  "request_id": "..."
}
```

Results come back in the same order as the input.

## `GET /api/health`

```json
{"status": "ok", "model_loaded": true, "model_version": "1.0.0", "n_trees": 336, "uptime_seconds": 81.2}
```

Use it for uptime checks (for example UptimeRobot every 5 minutes).

## `GET /api/monitoring`

| Field | Meaning |
|---|---|
| `requests_total`, `requests_by_endpoint`, `responses_by_status` | Traffic counters |
| `latency_ms.p50/p95/p99` | Server-side latency over the last 2,000 requests |
| `transactions_scored`, `decisions`, `alert_rate` | Volume and decision mix |
| `score_histogram` vs `reference_histogram` | Live score distribution vs the test-set distribution (10 buckets) |
| `score_drift_psi`, `drift_status` | Population Stability Index: < 0.1 `stable`, 0.1–0.25 `watch`, > 0.25 `drift` (investigate or retrain) |
| `recent_predictions`, `recent_errors` | Last 25 predictions, last 20 errors with request IDs |

Counters live in each serverless instance. Every request is also written as a structured JSON log line (`{"event":"request","path":...,"status":...,"latency_ms":...,"request_id":...}`) to Vercel's log stream, which is the durable record.

## Errors

Every error has the same shape and carries the request ID:

```json
{"error": "invalid_input", "detail": [{"field": "Amount", "message": "Input should be greater than or equal to 0"}], "request_id": "9f1c..."}
```

| Status | `error` | When |
|---|---|---|
| `422` | `invalid_input` | Missing field, wrong type, NaN/Infinity, negative amount, empty or > 1,000 batch, malformed JSON |
| `429` | `rate_limited` | More than 120 scoring requests per minute from one client. Honour the `Retry-After` header. |
| `404` | `http_error` | Unknown path |
| `500` | `internal_error` | Unexpected failure. No stack trace is returned; the error is logged with the request ID. |

## Examples

**Python**

```python
import httpx
txn = {"txn_id": "abc", "Amount": 120.0, **{f"V{i}": 0.0 for i in range(1, 29)}}
r = httpx.post("https://fraudshield-nine.vercel.app/api/predict", json=txn, timeout=10)
r.raise_for_status()
print(r.json()["decision"], r.json()["fraud_probability"])
```

**JavaScript**

```js
const r = await fetch("https://fraudshield-nine.vercel.app/api/predict/batch", {
  method: "POST",
  headers: { "content-type": "application/json" },
  body: JSON.stringify({ transactions }),
});
const { summary, results } = await r.json();
```

## Versioning

`model_version` follows semver. The input schema is fixed within a major version. Retraining with the same features bumps the minor version, and the threshold may change. The current threshold is always available from `/api/model`.
