# Model report: experiments, results and lessons

## 1. Problem framing

**Task:** binary classification. Given a card transaction, estimate P(fraud) and decide whether to approve it, send it for review, or block it.

**Why it is hard**
- **Extreme imbalance:** 492 frauds in 284,807 transactions (0.17%). A model that approves everything is 99.83% accurate and useless.
- **Asymmetric costs:** a missed fraud costs the transaction amount (chargeback). A false alarm costs analyst time and customer friction.
- **Time matters:** fraud patterns shift, so a model must be tested on transactions from *after* its training data.

**Metric choice**
- **Primary: PR-AUC** (average precision). It focuses on the rare positive class. ROC-AUC is reported but misleads here: the useless amount rule scores 0.38 and the Isolation Forest scores 0.95 ROC-AUC while catching almost nothing precisely.
- **Operating point:** precision, recall and F1 at a chosen threshold.
- **Business metric:** *net € saved* = fraud € stopped − €5 review cost × number of alerts, compared with having no model.

## 2. Data and split

- Source: ULB credit card fraud dataset (OpenML 1597). European cardholders, two days in September 2013. Features: `V1`–`V28` (PCA components released by the issuer), `Amount`. The OpenML copy omits the `Time` column, but rows stay in time order.
- **Chronological split, no shuffling:**

| Split | Rows | Frauds | Fraud rate | Used for |
|---|---|---|---|---|
| Train (first 60%) | 170,884 | 360 | 0.21% | Fitting |
| Validation (next 20%) | 56,961 | 57 | 0.10% | Early stopping, model selection, threshold |
| Test (last 20%) | 56,962 | 75 | 0.13% | Reported once, never tuned on |

- Feature engineering: `log_amount = log(1 + Amount)`, added to help the linear and neural models with the heavy-tailed amount. Features were standardised for the linear model and MLP only (trees don't need it). Training and serving share the same feature function.

## 3. Threshold selection

For each model we searched thresholds on the **validation** set and kept the one that minimises

`cost = Σ(amount of missed frauds) + €5 × (number of alerts)`

That threshold was then applied unchanged on the test set. This mirrors production, where you must commit to a threshold before seeing future data.

## 4. Experiments

All models were trained on the same split with seed 42 (`python ml/train.py` reproduces everything in about a minute).

| # | Model | Val PR-AUC | Test PR-AUC | ROC-AUC | Precision | Recall | F1 | Caught | False alarms | Net € saved | Train time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0a | Baseline: predict all legit | 0.001 | 0.001 | 0.500 | 0% | 0% | 0.00 | 0/75 | 0 | €0 | – |
| 0b | Baseline: large-amount rule (cut-off tuned on validation: flags > ~€1,335) | 0.002 | 0.001 | 0.382 | 0% | 1% | 0.01 | 1/75 | 276 | €120 | – |
| 1 | Logistic Regression | 0.652 | 0.700 | 0.974 | 64% | 72% | 0.68 | 54/75 | 30 | €4,310 | 0.1 s |
| 2 | Logistic Regression (class-weighted) | 0.774 | 0.744 | 0.982 | 91% | 68% | 0.78 | 51/75 | 5 | €4,148 | 0.1 s |
| 3 | Isolation Forest (unsupervised) | 0.021 | 0.033 | 0.947 | 5% | 39% | 0.09 | 29/75 | 561 | €695 | 0.4 s |
| 4 | Neural Net (MLP 64-32) | 0.763 | 0.814 | 0.968 | 95% | 73% | 0.83 | 55/75 | 3 | €4,760 | 2.2 s |
| 5 | Random Forest (300 trees) | 0.767 | 0.791 | 0.939 | 36% | 80% | 0.49 | 60/75 | 109 | €4,486 | 25 s |
| 6 | XGBoost | 0.790 | 0.804 | 0.978 | 90% | 76% | 0.83 | 57/75 | 6 | €4,776 | 7.0 s |
| 7 | **LightGBM ★ deployed** | 0.782 | 0.790 | 0.982 | 90% | 72% | 0.80 | 54/75 | 6 | €4,779 | 2.6 s |
| 8 | LightGBM (class-weighted) | 0.753 | 0.800 | 0.973 | 64% | 80% | 0.71 | 60/75 | 34 | €4,861 | 3.6 s |

Test PR-AUC 95% bootstrap confidence interval for the deployed model: **0.69 – 0.86**.

### Why LightGBM was deployed

1. **It is in the top group.** XGBoost (0.804), the MLP (0.814) and Random Forest (0.791) all fall inside the deployed model's 95% bootstrap interval (0.69–0.86): with only 75 test frauds, a 0.02 PR-AUC gap is about one transaction. We did not pick the winner off the test set; selection used validation PR-AUC.
2. **Best operating point for the business:** 90% precision and among the highest net € saved, with only 6 false alarms in 56,887 legit transactions.
3. **Deployable at serverless scale:** its trees export to a 300 KB JSON that a pure-NumPy engine evaluates exactly (verified by a parity test). The MLP would need a deep-learning runtime and is harder to explain.
4. **Explainable per decision:** tree-path attributions give each prediction its own top risk factors, which an analyst or regulator can read.

### Feature importance (share of split gain, deployed model)

V17 34% · V14 21% · V12 12% · V10 7% · V4 4% · V11 2% · everything else < 2% each. `Amount` alone carries little signal, which is why the amount rule fails.

## 5. Learning points

1. **Accuracy and ROC-AUC lie on imbalanced data.** "Predict all legit" is 99.87% accurate on the test set. The Isolation Forest has 0.95 ROC-AUC but 5% precision. PR-AUC and cost tell the real story.
2. **A simple supervised model beats a clever unsupervised one when labels exist.** Logistic regression (0.70 PR-AUC) crushed the Isolation Forest (0.03). Anomaly detection is still useful for cold-start or label-free settings.
3. **Class weighting moves the operating point, not the ranking.** Weighted LightGBM caught 6 more frauds but raised 28 more false alarms; its PR-AUC was about the same. Tuning the threshold does the same job more transparently.
4. **The threshold is a business decision.** The default 0.5 happened to be cost-optimal for LightGBM, but for the class-weighted logistic regression it would have flagged 1,522 test transactions (vs 56 at its tuned threshold). Writing the cost function down forced us to think like a bank.
5. **Split by time, not at random.** A random split leaks future fraud patterns into training. Our test PR-AUC is honest, but lower than the 0.85+ often quoted from shuffled splits of this dataset.
6. **Small test sets need confidence intervals.** 75 frauds means each one moves recall by 1.3 points. We report bootstrap CIs and avoid over-claiming differences between the top models.
7. **Production constraints change model choice.** The best offline model is not automatically the best deployed model; size, cold start, latency and explainability matter.

## 6. Issues and obstacles

| Issue | What happened | How we solved it |
|---|---|---|
| Serverless bundle size | LightGBM + scikit-learn + SciPy add about 150 MB to the function (vs about 43 MB for FastAPI, Pydantic and NumPy) and slow cold starts | Exported trees to JSON and wrote a vectorised NumPy evaluator; parity test guarantees identical output |
| Native dependency on macOS | LightGBM failed to import: `Library not loaded: libomp.dylib` | `brew install libomp`, documented in Troubleshooting |
| SSL error downloading data | Python's bundled OpenSSL had no CA certificates (`CERTIFICATE_VERIFY_FAILED`) | Installed `certifi` and pointed `SSL_CERT_FILE` at it |
| Dataset has no `Time` column on OpenML | Couldn't build time-of-day features | Used row order (which is chronological) for the split; noted as a limitation |
| Vercel routing | Custom rewrites to `/api/index` produced 404s, and `.vercelignore`'s `data` pattern also removed `public/data` | Let Vercel's FastAPI preset route requests; anchored ignore patterns with `/` |
| Very few test frauds | Metrics are noisy | Bootstrap CIs; selection on validation; candid comparison |
| Monitoring on serverless | Each instance has its own memory, so counters reset and differ | In-memory dashboard for live demo + structured JSON logs to Vercel's durable log stream; Redis/Datadog listed in roadmap |

## 7. Interesting findings

- **Frauds are small.** The median test-set fraud is €4.69, versus €18.00 for legitimate transactions. Fraudsters seem to test stolen cards with small purchases, which is why "flag big transactions" catches almost nothing.
- **A handful of features carry most of the signal.** V17, V14, V12 and V10 provide about 74% of the gain.
- **Out-of-range inputs are a fraud signal.** 51% of test frauds trigger the API's "unusual values" warning versus 4.8% of legitimate transactions, so the warning doubles as a cheap secondary check.
- **Drift shows up immediately.** Replaying the fraud-enriched demo stream (~20× normal fraud rate) pushes PSI up within a few hundred transactions, which shows the monitor would catch a fraud wave or a data pipeline bug.

## 8. Limitations and next steps

- Data is from 2013 and covers two days in one region. Real deployment needs the issuer's own data and periodic retraining.
- PCA features can't be explained in business terms (e.g. "new merchant"). With raw data we would add velocity features (transactions per card per hour), merchant and device risk, and geo-distance.
- Next steps: calibrated probabilities (isotonic), SHAP (TreeSHAP) explanations, champion/challenger deployment, persistent metrics store, API keys per client, feedback loop from analyst decisions into retraining.
