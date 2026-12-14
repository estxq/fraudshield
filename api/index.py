"""
FraudShield API - real-time credit card fraud scoring.

Run locally:   uvicorn api.index:app --reload --port 8000
Docs:          http://localhost:8000/api/docs
"""
from __future__ import annotations

import math
import os
import sys
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, create_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fraudshield.monitoring import Monitor  # noqa: E402
from fraudshield.runtime import RAW_FEATURES, FraudModel  # noqa: E402

MAX_BATCH = 1000
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "120"))

model = FraudModel()
monitor = Monitor(model.meta["reference_score_hist"], model.threshold)

app = FastAPI(
    title="FraudShield API",
    version=model.version,
    description=(
        "Real-time credit card fraud scoring. A LightGBM model trained on 284,807 real "
        "European card transactions returns a fraud probability, a decision "
        "(APPROVE / REVIEW / BLOCK) and the features that drove the score."
    ),
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


# ----------------------------------------------------------------- schemas
_v_fields = {f"V{i}": (float, Field(..., description=f"PCA component {i} (anonymised by the card issuer)"))
             for i in range(1, 29)}
_TxnBase = create_model("_TxnBase", __config__=ConfigDict(extra="ignore"), **_v_fields)


class Transaction(_TxnBase):
    Amount: float = Field(..., ge=0, le=1_000_000, description="Transaction amount in EUR")
    txn_id: Optional[str] = Field(None, max_length=64, description="Your reference, echoed back")

    @field_validator(*[f"V{i}" for i in range(1, 29)], "Amount")
    @classmethod
    def finite(cls, v):
        if not math.isfinite(v):
            raise ValueError("must be a finite number")
        return v

    model_config = ConfigDict(json_schema_extra={"example": {
        "txn_id": "demo-1", "Amount": 1.0, **{f"V{i}": 0.0 for i in range(1, 29)}}})


class BatchRequest(BaseModel):
    transactions: list[Transaction] = Field(..., min_length=1, max_length=MAX_BATCH)


class Factor(BaseModel):
    feature: str
    value: float
    impact: float
    direction: str


class Prediction(BaseModel):
    txn_id: Optional[str] = None
    fraud_probability: float
    decision: str = Field(..., description="APPROVE, REVIEW (send to analyst / step-up auth) or BLOCK")
    risk_level: str
    threshold: float
    top_factors: list[Factor] = []
    warnings: list[str] = []


class PredictResponse(Prediction):
    model_version: str
    latency_ms: float
    request_id: str


class BatchResponse(BaseModel):
    model_version: str
    count: int
    summary: dict
    results: list[Prediction]
    latency_ms: float
    request_id: str


# ----------------------------------------------------------------- middleware
_hits: dict[str, deque] = defaultdict(deque)


@app.middleware("http")
async def observe(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    request.state.rid = rid
    start = time.perf_counter()
    path = request.url.path

    if request.method == "POST" and path.startswith("/api/predict"):
        ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0]
        q, now = _hits[ip], time.time()
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= RATE_LIMIT_PER_MIN:
            monitor.record_request(path, 429, 0, rid)
            return JSONResponse(status_code=429, headers={"Retry-After": "60", "X-Request-ID": rid},
                                content={"error": "rate_limited", "detail": f"Max {RATE_LIMIT_PER_MIN} scoring requests per minute per client.", "request_id": rid})
        q.append(now)

    try:
        response = await call_next(request)
    except Exception as exc:  # last-resort guard: never leak a stack trace
        monitor.record_error(path, repr(exc), rid)
        response = JSONResponse(status_code=500, content={"error": "internal_error",
                                "detail": "Unexpected server error. Quote the request_id when reporting.", "request_id": rid})
    ms = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = rid
    response.headers["X-Response-Time-ms"] = f"{ms:.2f}"
    if path.startswith("/api/"):
        monitor.record_request(path, response.status_code, ms, rid)
    return response


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    errs = [{"field": ".".join(str(x) for x in e["loc"][1:]), "message": e["msg"]} for e in exc.errors()][:20]
    monitor.record_error(request.url.path, f"validation: {errs[:3]}", request.state.rid)
    return JSONResponse(status_code=422, content={"error": "invalid_input", "detail": errs, "request_id": request.state.rid})


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"error": "http_error", "detail": exc.detail,
                                                              "request_id": getattr(request.state, "rid", None)})


# ----------------------------------------------------------------- routes
def _score(txns: list[Transaction]):
    rows = [t.model_dump() for t in txns]
    results = model.predict(rows)
    for r, t in zip(results, txns):
        r["txn_id"] = t.txn_id
    monitor.record_predictions(results, [t.txn_id for t in txns])
    return results


@app.get("/api/health", tags=["ops"])
def health():
    """Liveness + model readiness check."""
    return {"status": "ok", "model_loaded": True, "model_version": model.version,
            "n_trees": len(model.trees), "uptime_seconds": round(time.time() - monitor.started, 1)}


@app.get("/api/model", tags=["model"])
def model_info():
    """Model card: offline test metrics, threshold, feature importance."""
    m = model.meta
    return {k: m[k] for k in ("model_name", "model_variant", "version", "trained_at", "n_trees", "threshold",
                              "review_cost_eur", "features", "split", "test_metrics", "test_pr_auc_95ci",
                              "feature_importance")}


@app.post("/api/predict", response_model=PredictResponse, tags=["scoring"])
def predict(txn: Transaction, request: Request):
    """Score one transaction."""
    t0 = time.perf_counter()
    r = _score([txn])[0]
    return {**r, "model_version": model.version, "request_id": request.state.rid,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3)}


@app.post("/api/predict/batch", response_model=BatchResponse, tags=["scoring"])
def predict_batch(body: BatchRequest, request: Request):
    """Score up to 1,000 transactions in one call."""
    t0 = time.perf_counter()
    res = _score(body.transactions)
    dec = {d: sum(r["decision"] == d for r in res) for d in ("APPROVE", "REVIEW", "BLOCK")}
    return {"model_version": model.version, "count": len(res), "results": res,
            "summary": {**dec, "flagged_amount_eur": round(sum(t.Amount for t, r in zip(body.transactions, res)
                                                               if r["decision"] != "APPROVE"), 2)},
            "request_id": request.state.rid, "latency_ms": round((time.perf_counter() - t0) * 1000, 3)}


@app.get("/api/monitoring", tags=["ops"])
def monitoring():
    """Live traffic, latency percentiles, decision mix, error log and score drift (PSI)."""
    return monitor.snapshot()


@app.get("/api/schema", tags=["model"])
def schema():
    return {"required_fields": RAW_FEATURES, "optional_fields": ["txn_id"], "max_batch": MAX_BATCH}


# Local dev only: serve the static UI (on Vercel, /public is served by the CDN)
_PUBLIC = Path(__file__).resolve().parents[1] / "public"
if _PUBLIC.exists() and not os.getenv("VERCEL"):
    @app.get("/", include_in_schema=False)
    def _index():
        return FileResponse(_PUBLIC / "index.html")

    @app.get("/{path:path}", include_in_schema=False)
    def _static(path: str):
        f = (_PUBLIC / path).resolve()
        if _PUBLIC in f.parents and f.is_file():
            return FileResponse(f)
        raise HTTPException(404, "Not found")
