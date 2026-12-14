# Business plan: FraudShield as a fraud-scoring API for smaller payment players in Southeast Asia

## 1. The problem in business terms

- Card fraud losses worldwide run above **US$33 billion a year** (Nilson Report), and grow with e-commerce.
- Big banks build their own fraud teams and models. **Smaller players can't**: digital banks in their first years, payment gateways, BNPL providers, e-wallets, remittance apps and regional card issuers. They rely on static rules ("block anything over $1,000"), which our experiment shows catch **1 of 75 frauds while raising 276 false alarms**.
- In Singapore, the **Shared Responsibility Framework** (MAS and IMDA, in force since December 2024) can make financial institutions bear scam losses when they fall short on their duties. Better real-time detection is now a compliance and P&L issue, not only a technology one.

## 2. Value proposition

> One API call gives a fraud probability, a decision and the reasons behind it, priced per transaction.

| Customer pain | FraudShield answer | Evidence from this project |
|---|---|---|
| Rules miss most fraud | ML model learns fraud patterns from labelled data | 72% of fraud caught vs ~1% for an amount rule |
| Too many false alarms annoy customers | Cost-tuned threshold; REVIEW tier for step-up OTP instead of a hard decline | 90% of alerts are real fraud; 6 false alarms in 56,887 legit transactions |
| "Black box" worries compliance teams | Per-decision top risk factors, model card, versioned API | `top_factors` in every response, `/api/model` |
| No ML team or infrastructure | Hosted API, no setup, batch CSV for back-office | Live on Vercel; Swagger docs |
| Fear of silent model decay | Built-in drift monitoring (PSI) and latency tracking | `/api/monitoring` |

## 3. Target customers (beachhead first)

1. **Beachhead: payment gateways and e-commerce payment service providers in Singapore and Malaysia.** High transaction volume, card-not-present fraud, thin margins, small risk teams.
2. **Digital banks and e-wallets** in their first 3–5 years, before they build in-house ML.
3. **BNPL and consumer lending apps:** the same engine can score application fraud.
4. Later: **acquirers and processors** offering FraudShield as a white-label add-on to their merchants.

## 4. Business model

| Plan | For | Price (indicative) | Includes |
|---|---|---|---|
| **Starter** | Startups, < 100k txns/month | Free up to 10k txns, then S$0.003/txn | Shared model, dashboard, batch CSV |
| **Growth** | Gateways, e-wallets | S$0.0015/txn, S$1,500/month minimum | Model fine-tuned on the client's own labelled data, SLA 99.9%, alerts |
| **Enterprise** | Banks, processors | Annual licence from S$60k + success fee | Dedicated deployment in the client's cloud (data never leaves), custom features, audit support |

Optional **success-based pricing:** a share of the verified fraud € prevented versus the client's previous baseline, which our cost metric already measures.

## 5. Illustrative unit economics (Growth client)

Assumptions, not forecasts: 2 million transactions/month, fraud rate 0.15%, average fraud S$80, model catches 70% at 90% precision.

| Item | Monthly |
|---|---|
| Fraud attempted: 3,000 txns × S$80 | S$240,000 |
| Fraud stopped (70%) | **S$168,000** |
| Extra analyst reviews (≈ 2,330 alerts × S$3) | S$7,000 |
| FraudShield fee (2M × S$0.0015) | S$3,000 |
| **Client net benefit** | **≈ S$158,000** (> 50× the fee) |
| Our serving cost (serverless, ≈ 1.5 ms CPU per txn) | < S$100 |

The pure-NumPy runtime makes serving cost almost negligible, so gross margin is driven by onboarding and model-customisation work, not compute.

## 6. Go-to-market

1. **Pilot through Fintech Society and NUS networks:** offer 2–3 local payment startups a free 60-day **shadow-mode** pilot. FraudShield scores their historical and live traffic without blocking anything, and we report how much fraud it would have caught versus their current rules.
2. **Turn pilot results into case studies.** "Caught X% more fraud with Y% fewer false declines" is the sales pitch.
3. **Partner channel:** integrate with payment orchestration platforms and core-banking vendors so FraudShield shows up as a plug-in.
4. **Regulatory sandbox:** apply to the MAS FinTech Regulatory Sandbox or similar programmes for bank pilots that need a supervised setting.

## 7. Competition and differentiation

| | Large enterprise vendors (e.g. FICO, Featurespace, SAS) | Tools built into one payment platform (e.g. Stripe Radar) | **FraudShield** |
|---|---|---|---|
| Who it suits | Large banks and processors | Merchants already on that platform | Smaller players on any platform |
| Pricing | Enterprise contracts | Bundled with the platform | Pay per transaction, free tier |
| Integration | Typically a longer project | Built in | One REST call |
| Regional focus | Global | Global | Southeast Asia |

Our edge: **affordable, explainable, quick to integrate**, aimed at players too small for enterprise vendors and not locked into one payment platform.

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Model trained on public 2013 data won't match a client's traffic | Every Growth/Enterprise client gets a model retrained on their own labels; shadow-mode pilot proves value before go-live |
| Data privacy (PDPA, bank secrecy) | Accept only tokenised or derived features; Enterprise tier deploys inside the client's cloud |
| Model decay as fraudsters adapt | PSI drift alerts, monthly retraining, champion/challenger rollout |
| Liability for wrong decisions | Position as decision support: client keeps the final decision; REVIEW tier routes borderline cases to humans or OTP |
| Fraud patterns are adversarial | Combine ML score with rules and velocity features; feedback loop from confirmed fraud |

## 9. Roadmap

| Phase | Timeline | Milestones |
|---|---|---|
| **MVP (done)** | Dec 2026 | Live API + dashboard, 10-model benchmark, monitoring, docs |
| Pilot-ready | Q1 2027 | API keys and per-client quotas, persistent metrics (Redis/Postgres), TreeSHAP explanations, probability calibration, webhook alerts |
| First pilots | Q2 2027 | 2–3 shadow-mode pilots; velocity, merchant and device features on real client data |
| Commercial | H2 2027 | SOC 2 readiness, Enterprise in-VPC deployment, analyst case-management UI, feedback-driven retraining |

## 10. What we need

- Introductions to 2–3 payment startups or digital banks willing to run a shadow-mode pilot.
- Cloud credits for a persistent monitoring stack.
- Mentorship from Fintech Society alumni in risk and compliance roles.
