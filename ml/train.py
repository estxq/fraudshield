"""
FraudShield - training & experiment pipeline.

Runs every model we experimented with on the same chronological split,
picks the production model on the VALIDATION set, tunes its decision
threshold for minimum business cost, evaluates once on the untouched TEST
set, and exports a lightweight model artifact for the API.

Usage:
    python ml/train.py                 # full run (~3-6 min on a laptop)
    python ml/train.py --quick         # smaller models, for smoke tests
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "creditcard.csv"
ART = ROOT / "artifacts"
API_MODEL_DIR = ROOT / "api" / "model"
PUBLIC_DIR = ROOT / "public" / "data"

SEED = 42
REVIEW_COST_EUR = 5.0  # analyst cost of reviewing one flagged transaction
RAW_FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


# --------------------------------------------------------------------------- data
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering shared by training and serving (mirrored in api/model_runtime.py)."""
    out = df[RAW_FEATURES].copy()
    out["log_amount"] = np.log1p(out["Amount"].clip(lower=0))
    return out


def load_split():
    df = pd.read_csv(DATA)
    df["Class"] = df["Class"].astype(int)
    # Rows are in chronological order (original dataset is sorted by time),
    # so we split by position: no future information leaks into training.
    n = len(df)
    i_tr, i_va = int(n * 0.6), int(n * 0.8)
    parts = {"train": df.iloc[:i_tr], "val": df.iloc[i_tr:i_va], "test": df.iloc[i_va:]}
    out = {}
    for k, p in parts.items():
        out[k] = (add_features(p), p["Class"].to_numpy(), p)
    return out, df


# --------------------------------------------------------------------------- metrics
def best_cost_threshold(y, p, amount):
    """Threshold that minimises total cost = missed fraud amount + review cost of every alert."""
    best = (None, np.inf)
    for t in np.unique(np.concatenate([np.linspace(0.01, 0.99, 99), np.quantile(p, np.linspace(0.95, 0.9999, 200))])):
        flag = p >= t
        cost = amount[(y == 1) & ~flag].sum() + REVIEW_COST_EUR * flag.sum()
        if cost < best[1]:
            best = (float(t), float(cost))
    return best[0]


def evaluate(y, p, amount, thr):
    flag = p >= thr
    missed = amount[(y == 1) & ~flag].sum()
    caught = amount[(y == 1) & flag].sum()
    cost = missed + REVIEW_COST_EUR * flag.sum()
    no_model_cost = amount[y == 1].sum()  # do nothing: lose every fraud
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(p)) > 1 else 0.5,
        "threshold": float(thr),
        "precision": float(precision_score(y, flag, zero_division=0)),
        "recall": float(recall_score(y, flag, zero_division=0)),
        "f1": float(f1_score(y, flag, zero_division=0)),
        "alerts": int(flag.sum()),
        "frauds": int(y.sum()),
        "fraud_caught": int((flag & (y == 1)).sum()),
        "false_alarms": int((flag & (y == 0)).sum()),
        "fraud_eur_caught": float(caught),
        "fraud_eur_missed": float(missed),
        "total_cost_eur": float(cost),
        "savings_vs_no_model_eur": float(no_model_cost - cost),
    }


def bootstrap_ci(y, p, n=300, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        vals.append(average_precision_score(y[idx], p[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


# --------------------------------------------------------------------------- models
def run_models(S, quick=False):
    Xtr, ytr, _ = S["train"]
    Xva, yva, _ = S["val"]
    pos_w = (ytr == 0).sum() / (ytr == 1).sum()
    n_trees = 150 if quick else 2000

    models = {}

    def score_fn(m):
        return lambda X: m.predict_proba(X)[:, 1]

    # 0. Naive baselines -----------------------------------------------------
    m = DummyClassifier(strategy="prior").fit(Xtr, ytr)
    models["Baseline: predict all legit"] = dict(kind="baseline", fn=score_fn(m),
        note="Majority-class prior. PR-AUC equals the fraud rate.")

    amt_cut = float(np.quantile(Xtr["Amount"], 0.99))
    models["Baseline: rule (amount > 99th pct)"] = dict(kind="baseline",
        fn=lambda X: (X["Amount"].to_numpy() / (X["Amount"].to_numpy() + amt_cut)),
        note=f"Typical legacy rule: flag large transactions (> EUR {amt_cut:.0f}).")

    # 1. Logistic regression -------------------------------------------------
    t = time.time()
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xtr, ytr)
    models["Logistic Regression"] = dict(kind="linear", fn=score_fn(m), train_s=time.time() - t,
        note="Linear, unweighted.")

    t = time.time()
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")).fit(Xtr, ytr)
    models["Logistic Regression (class-weighted)"] = dict(kind="linear", fn=score_fn(m), train_s=time.time() - t,
        note="Balanced class weights - high recall, many false alarms.")

    # 2. Unsupervised anomaly detection ---------------------------------------
    t = time.time()
    m = IsolationForest(n_estimators=200, contamination="auto", random_state=SEED, n_jobs=-1).fit(Xtr[ytr == 0])
    raw_va = -m.score_samples(Xva)
    lo, hi = np.percentile(raw_va, [1, 99.9])
    models["Isolation Forest (unsupervised)"] = dict(kind="anomaly", train_s=time.time() - t,
        fn=lambda X, m=m, lo=lo, hi=hi: np.clip((-m.score_samples(X) - lo) / (hi - lo), 0, 1),
        note="Trained on legit transactions only - no labels needed.")

    # 3. MLP -------------------------------------------------------------------
    t = time.time()
    m = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-4,
        early_stopping=True, max_iter=60 if not quick else 15, random_state=SEED)).fit(Xtr, ytr)
    models["Neural Net (MLP 64-32)"] = dict(kind="neural", fn=score_fn(m), train_s=time.time() - t,
        note="2 hidden layers, early stopping.")

    # 4. Random forest ---------------------------------------------------------
    t = time.time()
    m = RandomForestClassifier(n_estimators=300 if not quick else 60, min_samples_leaf=2,
        n_jobs=-1, random_state=SEED).fit(Xtr, ytr)
    models["Random Forest"] = dict(kind="tree", fn=score_fn(m), train_s=time.time() - t,
        note="300 trees.")

    # 5. XGBoost ---------------------------------------------------------------
    t = time.time()
    m = xgb.XGBClassifier(n_estimators=n_trees, learning_rate=0.03, max_depth=5, subsample=0.8,
        colsample_bytree=0.7, eval_metric="aucpr", early_stopping_rounds=150,
        random_state=SEED, n_jobs=-1, tree_method="hist")
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    models["XGBoost"] = dict(kind="boosting", fn=score_fn(m), train_s=time.time() - t,
        note=f"Early-stopped at {m.best_iteration + 1} trees.")

    # 6. LightGBM (unweighted + weighted) -------------------------------------
    lgb_params = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_child_samples=40,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
        n_estimators=n_trees, random_state=SEED, verbose=-1)

    t = time.time()
    m_lgb = lgb.LGBMClassifier(**lgb_params)
    m_lgb.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
        callbacks=[lgb.early_stopping(150, verbose=False)])
    models["LightGBM"] = dict(kind="boosting", fn=score_fn(m_lgb), train_s=time.time() - t, obj=m_lgb,
        note=f"Early-stopped at {m_lgb.best_iteration_} trees.")

    t = time.time()
    m = lgb.LGBMClassifier(**lgb_params, scale_pos_weight=float(np.sqrt(pos_w)))
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
        callbacks=[lgb.early_stopping(150, verbose=False)])
    models["LightGBM (class-weighted)"] = dict(kind="boosting", fn=score_fn(m), train_s=time.time() - t, obj=m,
        note=f"scale_pos_weight = sqrt(neg/pos) = {np.sqrt(pos_w):.0f}; {m.best_iteration_} trees.")

    return models


# --------------------------------------------------------------------------- export
def export_lightgbm(model: lgb.LGBMClassifier, feature_names, path: Path):
    """Flatten LightGBM trees into compact arrays so the API needs only numpy (fits Vercel's limits)."""
    dump = model.booster_.dump_model(num_iteration=model.best_iteration_)
    trees = []
    for t in dump["tree_info"]:
        feat, thr, left, right, value, dleft = [], [], [], [], [], []

        def walk(node):
            idx = len(feat)
            feat.append(-1); thr.append(0.0); left.append(-1); right.append(-1); dleft.append(1)
            if "leaf_value" in node:
                value.append(node["leaf_value"])
                return idx
            value.append(node.get("internal_value", 0.0))
            assert node["decision_type"] == "<="
            feat[idx] = node["split_feature"]
            thr[idx] = node["threshold"]
            dleft[idx] = 1 if node["default_left"] else 0
            left[idx] = walk(node["left_child"])
            right[idx] = walk(node["right_child"])
            return idx

        walk(t["tree_structure"])
        trees.append(dict(f=feat, t=[round(x, 9) for x in thr], l=left, r=right,
                          v=[round(x, 9) for x in value], d=dleft))
    path.write_text(json.dumps({"format": "fraudshield-gbdt-v1", "features": list(feature_names),
                                "trees": trees}, separators=(",", ":")))
    return len(trees)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    for d in (ART, API_MODEL_DIR, PUBLIC_DIR):
        d.mkdir(parents=True, exist_ok=True)

    S, full = load_split()
    summary = {k: dict(rows=int(len(v[1])), frauds=int(v[1].sum()), fraud_rate=float(v[1].mean()))
               for k, v in S.items()}
    print("split:", json.dumps(summary, indent=1))

    models = run_models(S, quick=args.quick)
    Xva, yva, rva = S["val"]
    Xte, yte, rte = S["test"]
    amt_va, amt_te = rva["Amount"].to_numpy(), rte["Amount"].to_numpy()

    results, curves = [], {}
    for name, m in models.items():
        p_va = m["fn"](Xva)
        thr = best_cost_threshold(yva, p_va, amt_va)  # tuned on validation only
        t0 = time.perf_counter()
        p_te = m["fn"](Xte)
        infer_ms = (time.perf_counter() - t0) / len(Xte) * 1000
        r = dict(model=name, kind=m["kind"], note=m["note"],
                 val_pr_auc=float(average_precision_score(yva, p_va)),
                 test=evaluate(yte, p_te, amt_te, thr),
                 train_seconds=round(m.get("train_s", 0.0), 2),
                 infer_ms_per_txn=round(infer_ms, 5))
        results.append(r)
        prec, rec, _ = precision_recall_curve(yte, p_te)
        fpr, tpr, _ = roc_curve(yte, p_te)
        step_pr = max(1, len(prec) // 300); step_roc = max(1, len(fpr) // 300)
        curves[name] = dict(pr=dict(precision=prec[::step_pr].round(4).tolist(), recall=rec[::step_pr].round(4).tolist()),
                            roc=dict(fpr=fpr[::step_roc].round(5).tolist(), tpr=tpr[::step_roc].round(4).tolist()))
        m["p_te"] = p_te
        print(f"{name:42s} valPR={r['val_pr_auc']:.3f} testPR={r['test']['pr_auc']:.3f} "
              f"P={r['test']['precision']:.2f} R={r['test']['recall']:.2f} savings=EUR{r['test']['savings_vs_no_model_eur']:.0f}")

    # Production model = best VALIDATION PR-AUC among LightGBM variants (exportable to numpy runtime)
    candidates = [r for r in results if r["model"].startswith("LightGBM")]
    best = max(candidates, key=lambda r: r["val_pr_auc"])
    prod = models[best["model"]]
    best["selected_for_production"] = True
    best["test_pr_auc_95ci"] = bootstrap_ci(yte, prod["p_te"])
    print("PRODUCTION MODEL:", best["model"], best["test"])

    n_trees = export_lightgbm(prod["obj"], Xte.columns, API_MODEL_DIR / "model.json")

    # Feature importance (gain)
    booster = prod["obj"].booster_
    gain = booster.feature_importance("gain", iteration=prod["obj"].best_iteration_)
    imp = sorted(zip(Xte.columns, gain / gain.sum()), key=lambda x: -x[1])

    # Score distribution on the test set, for drift monitoring in the API
    bins = np.linspace(0, 1, 11)
    ref_hist = np.histogram(prod["p_te"], bins=bins)[0] / len(prod["p_te"])
    feat_stats = {c: dict(mean=float(S["train"][0][c].mean()), std=float(S["train"][0][c].std()),
                          p01=float(S["train"][0][c].quantile(0.001)), p99=float(S["train"][0][c].quantile(0.999)))
                  for c in RAW_FEATURES}

    meta = dict(
        model_name="FraudShield LightGBM", model_variant=best["model"], version="1.0.0",
        trained_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), n_trees=n_trees,
        threshold=best["test"]["threshold"], review_cost_eur=REVIEW_COST_EUR,
        features=list(Xte.columns), raw_features=RAW_FEATURES,
        split=summary, test_metrics=best["test"], test_pr_auc_95ci=best["test_pr_auc_95ci"],
        feature_importance=[dict(feature=f, gain_share=round(float(g), 4)) for f, g in imp],
        reference_score_hist=ref_hist.round(6).tolist(), feature_stats=feat_stats,
    )
    (API_MODEL_DIR / "meta.json").write_text(json.dumps(meta, indent=1))

    # Parity file: the numpy runtime must reproduce LightGBM exactly
    rng = np.random.default_rng(SEED)
    pidx = rng.choice(len(Xte), 300, replace=False)
    parity = dict(rows=rte.iloc[pidx][RAW_FEATURES].round(6).to_dict("records"),
                  expected=prod["obj"].predict_proba(Xte.iloc[pidx])[:, 1].round(8).tolist())
    (ROOT / "tests" / "parity.json").write_text(json.dumps(parity))

    # Demo data: REAL held-out test transactions (all test frauds + random legit), chronological order
    fraud_idx = np.where(yte == 1)[0]
    legit_idx = rng.choice(np.where(yte == 0)[0], 2500, replace=False)
    keep = np.sort(np.concatenate([fraud_idx, legit_idx]))
    demo = rte.iloc[keep][RAW_FEATURES + ["Class"]].copy()
    demo.insert(0, "txn_id", [f"T{int(i) + 1:06d}" for i in rte.index[keep]])
    demo[RAW_FEATURES] = demo[RAW_FEATURES].round(6)
    (PUBLIC_DIR / "demo_transactions.json").write_text(json.dumps(demo.to_dict("records"), separators=(",", ":")))
    demo.head(200).drop(columns=["Class"]).to_csv(PUBLIC_DIR / "sample_batch.csv", index=False)

    report = dict(split=summary, review_cost_eur=REVIEW_COST_EUR, results=results,
                  production_model=best["model"], feature_importance=meta["feature_importance"][:15])
    (ART / "experiment_results.json").write_text(json.dumps(report, indent=1))
    (PUBLIC_DIR / "experiments.json").write_text(json.dumps(dict(**report, curves=curves), separators=(",", ":")))
    print("wrote artifacts.")


if __name__ == "__main__":
    main()
