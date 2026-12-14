"""In-process monitoring: traffic, latency, errors, alert rate and score drift (PSI).

Serverless note: each warm instance keeps its own counters. Every request is
also written as one structured JSON log line, so the platform log drain
(Vercel Logs) holds the complete, durable record.
"""
from __future__ import annotations

import json
import math
import threading
import time
from collections import Counter, deque

_BINS = 10


class Monitor:
    def __init__(self, reference_hist: list[float], threshold: float):
        self.lock = threading.Lock()
        self.started = time.time()
        self.ref = reference_hist
        self.threshold = threshold
        self.requests = Counter()       # by endpoint
        self.status = Counter()         # by status code
        self.errors = deque(maxlen=20)  # recent errors
        self.latency = deque(maxlen=2000)
        self.scored = 0
        self.decisions = Counter()
        self.score_hist = [0] * _BINS
        self.recent = deque(maxlen=25)

    # ------------------------------------------------------------- recording
    def record_request(self, path: str, status: int, ms: float, request_id: str):
        with self.lock:
            self.requests[path] += 1
            self.status[str(status)] += 1
            self.latency.append(ms)
        print(json.dumps({"event": "request", "path": path, "status": status,
                          "latency_ms": round(ms, 2), "request_id": request_id}), flush=True)

    def record_error(self, path: str, message: str, request_id: str):
        with self.lock:
            self.errors.append({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                "path": path, "error": message[:300], "request_id": request_id})
        print(json.dumps({"event": "error", "path": path, "error": message[:300],
                          "request_id": request_id}), flush=True)

    def record_predictions(self, results: list[dict], ids: list[str | None]):
        with self.lock:
            for r, tid in zip(results, ids):
                p = r["fraud_probability"]
                self.scored += 1
                self.decisions[r["decision"]] += 1
                self.score_hist[min(int(p * _BINS), _BINS - 1)] += 1
                self.recent.appendleft({"txn_id": tid, "p": p, "decision": r["decision"],
                                        "time": time.strftime("%H:%M:%S", time.gmtime())})

    # ------------------------------------------------------------- reporting
    def psi(self):
        n = sum(self.score_hist)
        if n < 50:
            return None
        total = 0.0
        for live, ref in zip(self.score_hist, self.ref):
            a, e = max(live / n, 1e-4), max(ref, 1e-4)
            total += (a - e) * math.log(a / e)
        return round(total, 4)

    def snapshot(self):
        with self.lock:
            lat = sorted(self.latency)
            pct = (lambda q: round(lat[min(len(lat) - 1, int(q * len(lat)))], 2) if lat else None)
            n = max(self.scored, 1)
            psi = self.psi()
            alerts = self.decisions["REVIEW"] + self.decisions["BLOCK"]
            return {
                "uptime_seconds": round(time.time() - self.started, 1),
                "requests_total": sum(self.requests.values()),
                "requests_by_endpoint": dict(self.requests),
                "responses_by_status": dict(self.status),
                "latency_ms": {"p50": pct(0.5), "p95": pct(0.95), "p99": pct(0.99), "samples": len(lat)},
                "transactions_scored": self.scored,
                "decisions": dict(self.decisions),
                "alert_rate": round(alerts / n, 4),
                "score_histogram": self.score_hist,
                "reference_histogram": self.ref,
                "score_drift_psi": psi,
                "drift_status": None if psi is None else ("stable" if psi < 0.1 else "watch" if psi < 0.25 else "drift"),
                "recent_predictions": list(self.recent),
                "recent_errors": list(self.errors),
                "note": "Counters are per serverless instance; durable per-request logs go to the platform log stream.",
            }
