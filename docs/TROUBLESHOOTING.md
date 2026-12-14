# Troubleshooting

Each entry lists the symptom, the cause, and the fix. If none match, open an issue with the command you ran, the full error, and (for API problems) the `request_id`.

## Setup and training

**`OSError: dlopen(... lib_lightgbm.dylib) ... Library not loaded: @rpath/libomp.dylib`**
macOS lacks the OpenMP runtime that LightGBM and XGBoost use. Fix: `brew install libomp`, then rerun.

**`URLError: [SSL: CERTIFICATE_VERIFY_FAILED]` when downloading the dataset**
The python.org installer on macOS ships without CA certificates. Fix either way:
```bash
/Applications/Python\ 3.13/Install\ Certificates.command
# or
pip install certifi && export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")
```

**`FileNotFoundError: data/creditcard.csv`**
The dataset isn't committed (150 MB). Follow step 1 in the README. Make sure the file has a `Class` column and **no** `Time` column (drop it if you used the Kaggle copy).

**`ModuleNotFoundError: No module named 'lightgbm'` (or xgboost, pandas)**
You installed only the serving requirements. Use `pip install -r requirements-ml.txt` for training.

**Training numbers differ slightly from the README**
Results are seeded (`SEED = 42`), but LightGBM/XGBoost multithreading and library versions can shift metrics in the third decimal. Differences beyond about ±0.02 PR-AUC usually mean a different data file or split.

**`pytest` fails `test_parity_with_lightgbm`**
`tests/parity.json` and `api/model/model.json` came from different training runs. Re-run `python ml/train.py`, which regenerates both together.

## Running locally

**`ModuleNotFoundError: No module named 'api'` when running uvicorn or pytest**
Run commands from the repository root: `uvicorn api.index:app --port 8000`.

**Port already in use**
`uvicorn api.index:app --port 8001`, or free the port: `lsof -ti:8000 | xargs kill`.

**Dashboard loads but says "API unreachable"**
The UI calls `/api/...` on the same origin. Open the app through uvicorn (http://localhost:8000), not by double-clicking `public/index.html`.

## Calling the API

**`422 invalid_input`**
Read `detail`: each entry names the field and the problem. Common causes:
- missing one of `V1`–`V28` or `Amount` (all 29 are required)
- `Amount` negative or above 1,000,000
- `NaN`/`Infinity` or strings such as `"12.5"` with commas
- batch is empty or has more than 1,000 rows (split it)
- body isn't valid JSON, or the `content-type: application/json` header is missing

**`429 rate_limited`**
More than 120 scoring requests per minute from one IP. Wait for `Retry-After` seconds, or send transactions in batches of up to 1,000 instead of one by one. Self-hosters can raise the limit with the `RATE_LIMIT_PER_MIN` environment variable.

**`500 internal_error`**
Shouldn't happen. Note the `request_id`, then search for it in Vercel → Project → Logs (or your uvicorn console) to find the logged exception.

**Every transaction comes back `APPROVE`**
Check you are sending the PCA features `V1`–`V28` from the same source as the training data. Sending raw card fields or zeros gives "average" transactions, which are legitimate. Try the samples in `public/data/sample_batch.csv`.

**Response includes `warnings`**
Some inputs are outside the 0.1–99.9% range seen in training. The score is still returned. Extreme values are common in fraud, but treat the exact probability with care, and if it happens on most traffic, check for a unit or scaling bug upstream.

**CSV upload says "Missing columns"**
The header row must contain `V1`…`V28` and `Amount` exactly (case-sensitive). `txn_id` is optional. Remove quotes and use commas as separators.

## Deployment (Vercel)

**Build fails with "Serverless Function exceeds maximum size"**
Training libraries got into the serving bundle. `requirements.txt` must contain only `fastapi`, `pydantic` and `numpy`; training deps belong in `requirements-ml.txt`. Check `.vercelignore` excludes `/.venv`, `/data` and `/ml`.

**`/data/*.json` returns 404 on Vercel but works locally**
An unanchored pattern such as `data` in `.vercelignore` also matches `public/data`. Use `/data`.

**API routes return `{"detail":"Not Found"}` after deploying**
Remove custom `rewrites` pointing to `/api/index`. Vercel's FastAPI preset routes every request to the app in `api/index.py` and serves `public/` from the CDN. If you just redeployed, retry with a query string (`/api/health?x=1`) to bypass a cached 404.

**First request after idle is slow (300–800 ms)**
That is a serverless cold start (loading Python and the 300 KB model). Warm requests take tens of milliseconds. For production, keep it warm with a health check every 5 minutes, or move to an always-on container (Render, Cloud Run with min instances).

**Monitoring numbers jump or reset**
Each serverless instance keeps its own in-memory counters and instances are recycled. Use Vercel → Logs (structured JSON per request) for the complete history.

**Deploying to a different region**
Change `"regions": ["sin1"]` in `vercel.json` (e.g. `iad1`, `fra1`) and redeploy.
