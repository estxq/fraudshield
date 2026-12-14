import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from api.index import app, model
from api.fraudshield.runtime import build_features

client = TestClient(app)
ROOT = Path(__file__).resolve().parents[1]
DEMO = json.loads((ROOT / "public/data/demo_transactions.json").read_text())


def _txn(row):
    return {k: v for k, v in row.items() if k != "Class"}


def test_parity_with_lightgbm():
    """The numpy runtime must reproduce LightGBM's probabilities."""
    p = json.loads((ROOT / "tests/parity.json").read_text())
    got = model.predict_proba(build_features(p["rows"]))
    assert np.allclose(got, p["expected"], atol=1e-6), np.abs(got - np.array(p["expected"])).max()


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_fraud_and_legit():
    fraud = next(r for r in DEMO if r["Class"] == 1)
    r = client.post("/api/predict", json=_txn(fraud))
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["fraud_probability"] <= 1
    assert body["decision"] in {"APPROVE", "REVIEW", "BLOCK"}
    assert body["top_factors"] and "X-Request-ID" in r.headers


def test_batch_and_quality():
    rows = [_txn(r) for r in DEMO[:1000]]
    r = client.post("/api/predict/batch", json={"transactions": rows})
    assert r.status_code == 200
    res = r.json()["results"]
    y = np.array([d["Class"] for d in DEMO[:1000]])
    p = np.array([x["fraud_probability"] for x in res])
    assert p[y == 1].mean() > p[y == 0].mean() + 0.3


def test_validation_errors():
    bad = _txn(DEMO[0]); bad["Amount"] = -5; del bad["V3"]
    r = client.post("/api/predict", json=bad)
    assert r.status_code == 422
    fields = {e["field"] for e in r.json()["detail"]}
    assert {"Amount", "V3"} <= fields
    assert client.post("/api/predict", content="not json", headers={"content-type": "application/json"}).status_code == 422
    assert client.post("/api/predict/batch", json={"transactions": []}).status_code == 422


def test_monitoring():
    m = client.get("/api/monitoring").json()
    assert m["transactions_scored"] > 0 and "latency_ms" in m
