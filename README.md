# MoodLens

MoodLens is an educational Natural Language Processing (NLP) web application that classifies short English sentences into six emotions: **joy**, **sadness**, **anger**, **love**, **fear**, and **surprise**.

> **Educational Disclaimer:** MoodLens is an experimental portfolio and educational tool. Predictions and estimated model scores are not a psychological, clinical, or medical assessment.

---

## Architecture

- **Frontend:** React + TanStack Start + TanStack Router + Tailwind CSS (`src/`)
- **Backend:** Python 3.12 + FastAPI (`backend/`)
- **Primary ML Model:** Scikit-learn pipeline (`backend/emotion_model/emotion_model.pkl` and `backend/emotion_model/emotion_labels.pkl`)
- **Optional AI Assistant:** Server-side Google Gemini integration (`POST /gemini/correct` and `POST /gemini/analyze`)

The trained ML model is the **primary classifier** and runs independently of Gemini. If `GEMINI_API_KEY` is missing, quota is exceeded, or Gemini fails/times out, ML predictions (`/predict`) and health checks (`/health`) continue to work normally.

---

## Machine Learning Model

- **Dataset:** ~16,000 labeled text examples (12,800 training / 3,200 test) across six balanced/imbalanced emotion classes.
- **Feature Extraction (TF-IDF):** Combines **word-level** and **character-level** TF-IDF features to capture both vocabulary and subword/punctuation patterns.
- **Classifier & Calibration:** Uses a class-balanced **SGDClassifier** wrapped with **sigmoid probability calibration** so `predict_proba()` outputs calibrated scores across all six classes.
- **Preprocessing Contract:** The backend passes trimmed raw text (1–500 characters, containing at least one ASCII letter) directly to the exported pipeline without stopword removal, matching the saved vocabulary.
- **Score Interpretation & Caveats:** Scores are returned as decimals in `[0, 1]` and displayed as sorted percentages. Because the test split was inspected multiple times during notebook experimentation (`NLP_Project.ipynb`), reported test metrics should be treated as development estimates rather than an untouched final holdout benchmark.

---

## Optional Google Gemini Integration

When `GEMINI_API_KEY` is configured on the FastAPI backend:
- **Grammar Correction (`POST /gemini/correct`):** Suggests spelling/grammar fixes while preserving emotional intent. The user must explicitly click **Accept** or **Reject**; input is never silently overwritten.
- **Second Opinion (`POST /gemini/analyze`):** Provides an independent AI-assisted emotion label, a short explanation, and qualitative confidence (`low`, `medium`, or `high`) without numeric probabilities.
- **Disagreement Handling:** When the ML model and Gemini disagree, both results are shown separately with clear attribution—scores are never averaged and Gemini never replaces the ML prediction.

---

## Local Setup & Startup

### 1. Backend (FastAPI)

From `backend/`:

```powershell
# Create backend/.env from backend/.env.example and set CORS_ORIGINS (and optional GEMINI_API_KEY)
Copy-Item .env.example .env

# Start FastAPI on http://127.0.0.1:8000
$env:CORS_ORIGINS = "http://localhost:8080,http://127.0.0.1:8080"
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

See [backend/README.md](backend/README.md) for full endpoint documentation.

### 2. Frontend (React + TanStack Start)

From the repository root:

```powershell
# Copy .env.example to .env.local and set VITE_API_BASE_URL=http://127.0.0.1:8000
Copy-Item .env.example .env.local

npm install
npm run dev
```

---

## Environment Variables

| Project | Variable | Purpose |
| --- | --- | --- |
| **Frontend** | `VITE_API_BASE_URL` | Public HTTPS origin of the FastAPI backend (no trailing `/predict`). |
| **Backend** | `CORS_ORIGINS` | Comma-separated exact frontend origins (e.g., `https://your-frontend.vercel.app`). Never use `*`. |
| **Backend** | `GEMINI_API_KEY` | Optional server-side Google AI Studio API key. Leave empty to disable Gemini. Never prefix with `VITE_`. |
| **Backend** | `GEMINI_MODEL` | Gemini model ID (default: `gemini-3.5-flash-lite`). Configurable without code changes. |
| **Backend** | `MAX_REQUEST_BODY_BYTES` | Optional max JSON body size in bytes (default: `8192`). |

---

## Tests, Lint & Build

### Frontend

```sh
npm test -- --maxWorkers=2
npm run lint
npm run build
```

### Backend

From `backend/`:

```powershell
.venv\Scripts\python.exe -m pytest
```

The automated backend suite tests the real `.pkl` model and mocked Gemini responses (success, missing key, timeout, HTTP 429, HTTP 500/502, invalid output). The live Gemini API test is opt-in (`RUN_REAL_GEMINI_TEST=1`) and skipped by default.

---

## Vercel Deployment (Two Projects)

Deploy the frontend and backend as **two separate Vercel projects** connected to the same GitHub repository:

1. **Backend Project (FastAPI):**
   - **Root Directory:** `backend`
   - **Entrypoint:** Auto-detected via `backend/pyproject.toml` (`app/main.py`) with `backend/requirements.txt` and `backend/emotion_model/*.pkl` bundled inside `backend/`.
   - **Environment Variables:** `GEMINI_API_KEY`, `GEMINI_MODEL` (`gemini-3.5-flash-lite`), `CORS_ORIGINS` (`https://<your-frontend-domain>`).
2. **Frontend Project (TanStack Start):**
   - **Root Directory:** `.` (repository root)
   - **Framework Preset:** `tanstack-start` (configured in `vercel.json` using Nitro).
   - **Environment Variables:** `VITE_API_BASE_URL` (`https://<your-backend-domain>`).

After both projects are deployed, verify `CORS_ORIGINS` on the backend matches the exact production frontend URL.

---

## Known Limitations

- In-process rate limiting on Gemini endpoints (`SlidingWindowRateLimiter`, 10 req/min per IP) is per serverless instance; for strict multi-instance limits, add edge/proxy rate limiting.
- Cold starts on serverless Python functions load the ~27.4 MB `emotion_model.pkl` artifact into memory.
- Short, ambiguous, or non-English sentences may produce lower-confidence or unexpected classifications.
