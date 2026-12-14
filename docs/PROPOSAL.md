# Project proposal: FraudShield, real-time credit card fraud detection

## Problem statement

Card fraud costs issuers, merchants and cardholders billions of dollars a year. Many smaller payment players still use static rules that miss most fraud and decline good customers. We will build a machine-learning service that scores each card transaction in real time, decides whether to approve, review or block it, and explains why.

## Objectives

1. Build a full ML pipeline on real transaction data: preprocessing, feature engineering, model training, threshold tuning and evaluation.
2. Show that ML clearly beats baselines (majority class and an amount-based business rule) on metrics suited to extreme class imbalance.
3. Deploy the model on a real cloud platform as a REST API with a web interface, input validation, error handling and monitoring.
4. Document the system so someone else can reproduce, run, call and troubleshoot it.
5. Outline a business case for commercialising the service.

## Data

- **Credit Card Fraud Detection** dataset (ULB Machine Learning Group): 284,807 real transactions by European cardholders over two days in September 2013, of which 492 (0.17%) are fraud.
- Features: 28 anonymised PCA components (`V1`–`V28`) and `Amount`; label `Class`.
- Public, ODbL licence, available from OpenML (ID 1597) and Kaggle.

## Approach

| Stage | Plan |
|---|---|
| Split | Chronological 60/20/20 train/validation/test to avoid look-ahead leakage |
| Baselines | Predict-all-legit; rule "flag amount above 99th percentile" |
| Models | Logistic regression (± class weights), Isolation Forest (unsupervised), MLP, Random Forest, XGBoost, LightGBM (± class weights) |
| Imbalance | Class weighting vs. threshold tuning |
| Threshold | Minimise business cost: missed fraud € + review cost per alert |
| Explainability | Feature importance + per-prediction top factors |
| Deployment | FastAPI on Vercel serverless; static web UI |
| Monitoring | Latency, error rate, decision mix, score drift (PSI), structured logs |

## Success metrics

| Metric | Target |
|---|---|
| Test PR-AUC | ≥ 0.75 and far above baselines |
| Precision at operating threshold | ≥ 80% (few false alarms) |
| Recall at operating threshold | ≥ 70% |
| Net € saved vs. no model | Positive and higher than the rule baseline |
| API latency (warm, in region) | < 100 ms per transaction |

## Deliverables

GitHub repository with README and documentation · live web app and API · presentation with live demo · model report · business plan.

## Timeline

| Week | Work |
|---|---|
| 1 | Data exploration, split design, baselines |
| 2 | Model experiments and threshold tuning |
| 3 | API, runtime, tests |
| 4 | Web UI, monitoring, deployment |
| 5 | Documentation, business plan, presentation |

## Risks

Small number of fraud cases (noisy metrics) → bootstrap confidence intervals · serverless size limits → lightweight inference runtime · anonymised features limit business explanations → per-prediction attributions plus a clear limitations section.
