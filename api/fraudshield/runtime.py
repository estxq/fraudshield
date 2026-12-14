"""
Numpy-only inference runtime for the exported LightGBM model.

Why: scikit-learn + LightGBM + scipy exceed the size limit of a serverless
function and add seconds to cold starts. The trained trees are flattened to
arrays (see ml/train.py::export_lightgbm) and evaluated here with vectorised
numpy. tests/test_parity.py checks this reproduces LightGBM's own output.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parents[1] / "model"
RAW_FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def build_features(rows: list[dict]) -> np.ndarray:
    """Mirror of ml/train.py::add_features. Returns (n, 30) matrix."""
    raw = np.array([[float(r[f]) for f in RAW_FEATURES] for r in rows], dtype=np.float64)
    log_amount = np.log1p(np.clip(raw[:, -1], 0, None))[:, None]
    return np.hstack([raw, log_amount])


class _Tree:
    __slots__ = ("f", "t", "l", "r", "v", "is_leaf", "depth")

    def __init__(self, d):
        self.f = np.asarray(d["f"], dtype=np.int64)
        self.t = np.asarray(d["t"], dtype=np.float64)
        self.l = np.asarray(d["l"], dtype=np.int64)
        self.r = np.asarray(d["r"], dtype=np.int64)
        self.v = np.asarray(d["v"], dtype=np.float64)
        self.is_leaf = self.f < 0
        self.depth = self._depth()

    def _depth(self):
        depth, stack = 0, [(0, 0)]
        while stack:
            n, d = stack.pop()
            depth = max(depth, d)
            if not self.is_leaf[n]:
                stack += [(self.l[n], d + 1), (self.r[n], d + 1)]
        return depth


class FraudModel:
    def __init__(self, model_dir: Path = MODEL_DIR):
        spec = json.loads((model_dir / "model.json").read_text())
        if spec.get("format") != "fraudshield-gbdt-v1":
            raise ValueError("Unsupported model format")
        self.meta = json.loads((model_dir / "meta.json").read_text())
        self.features = spec["features"]
        self.trees = [_Tree(t) for t in spec["trees"]]
        self.threshold = float(self.meta["threshold"])
        self.version = self.meta["version"]

    # ------------------------------------------------------------------ scoring
    def raw_score(self, X: np.ndarray, explain: bool = False):
        n = X.shape[0]
        score = np.zeros(n)
        contrib = np.zeros((n, X.shape[1])) if explain else None
        rows = np.arange(n)
        for tr in self.trees:
            node = np.zeros(n, dtype=np.int64)
            for _ in range(tr.depth):
                leaf = tr.is_leaf[node]
                if leaf.all():
                    break
                f = tr.f[node]
                go_left = X[rows, np.where(leaf, 0, f)] <= tr.t[node]
                nxt = np.where(go_left, tr.l[node], tr.r[node])
                nxt = np.where(leaf, node, nxt)
                if explain:
                    # Saabas attribution: each split credits its feature with the change in node value
                    delta = tr.v[nxt] - tr.v[node]
                    np.add.at(contrib, (rows[~leaf], f[~leaf]), delta[~leaf])
                node = nxt
            score += tr.v[node]
        return (score, contrib) if explain else score

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.raw_score(X)))

    def predict(self, rows: list[dict], explain: bool = True, top_k: int = 4) -> list[dict]:
        X = build_features(rows)
        raw, contrib = self.raw_score(X, explain=True)
        prob = 1.0 / (1.0 + np.exp(-raw))
        stats = self.meta["feature_stats"]
        out = []
        for i, p in enumerate(prob):
            res = {
                "fraud_probability": round(float(p), 6),
                "decision": self.decision(float(p)),
                "risk_level": self.risk_level(float(p)),
                "threshold": self.threshold,
            }
            if explain:
                c = contrib[i]
                order = np.argsort(-np.abs(c))[:top_k]
                res["top_factors"] = [
                    {"feature": self.features[j], "value": round(float(X[i, j]), 4),
                     "impact": round(float(c[j]), 4),
                     "direction": "raises risk" if c[j] > 0 else "lowers risk"}
                    for j in order if abs(c[j]) > 1e-9
                ]
            warn = [f for f in RAW_FEATURES
                    if not (stats[f]["p01"] <= rows[i][f] <= stats[f]["p99"])]
            if warn:
                res["warnings"] = [f"Unusual values (outside 99.8% of training data): {', '.join(warn)}. "
                                   "Extreme values are common in fraud, but treat the exact score with care."]
            out.append(res)
        return out

    def decision(self, p: float) -> str:
        if p >= max(0.9, self.threshold):
            return "BLOCK"
        if p >= self.threshold:
            return "REVIEW"
        return "APPROVE"

    @staticmethod
    def risk_level(p: float) -> str:
        return "high" if p >= 0.5 else "medium" if p >= 0.1 else "low"
