# MoodLens backend

FastAPI service for the existing exported MoodLens emotion model. It loads
`backend/emotion_model/emotion_model.pkl` and
`backend/emotion_model/emotion_labels.pkl` (relative to `backend/`). It does
not train, change, or replace the model.

An optional Google Gemini assistant adds grammar correction, an independent
second emotion interpretation, and service status reporting. Gemini is
server-side only. When it is not configured or unavailable, ML predictions
continue to work normally.

## Inference decision

The backend uses the trimmed original text directly for inference.

- Remove only leading and trailing whitespace.
- Reject empty or whitespace-only text.
- Reject text with no ASCII letter (punctuation, numbers, or emoji only).
- Do not apply NLTK stopword removal or the notebook cleaning pipeline.
- Do not change valid text before prediction.

Phase 2A showed that the saved word vocabulary contains English stopwords and
that raw input reproduces the documented example. Full notebook cleaning
changes the model scores. The final training preprocessing is not known, so
the API does not guess or apply it.

## Requirements

- Python 3.12
- Existing files in `emotion_model/`
- Dependencies in `requirements.txt` (runtime) and `requirements-dev.txt`
  (tests)

The verified runtime pins are:

```text
fastapi==0.168.1
uvicorn==0.57.0
pydantic==2.14.4
google-genai==3.11.1
numpy==2.0.2
scipy==1.15.2
scikit-learn==1.6.1
joblib==1.4.2
threadpoolctl==3.5.0
```

The ML package pins and model artifacts are unchanged. `google-genai` is only
used by the optional Gemini assistant.

## Configuration

Process environment variables are supported for production hosting. For local
development, the backend also loads `backend/.env` if present using a small
stdlib-only parser. Process environment variables override values in
`backend/.env`. `backend/.env` is ignored by Git; use `backend/.env.example` as
a placeholder-only template. Do not put real secrets in `.env.example` or any
`VITE_*` variable.

| Variable | Default | Purpose |
| --- | --- | --- |
| `CORS_ORIGINS` | empty | Comma-separated exact frontend origins. Wildcards and paths are rejected. |
| `MAX_REQUEST_BODY_BYTES` | `8192` | Maximum request body size in bytes. |
| `GEMINI_API_KEY` | empty | Optional server-side Google AI Studio API key. Empty disables Gemini. |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model name. |

Set `CORS_ORIGINS` to the exact frontend origin. For local development, use the
origins of the frontend dev server. Production must list the deployed frontend
origin and must not use `*`. Never expose `GEMINI_API_KEY` to the frontend and
never prefix it with `VITE_`.

## Run locally

From `backend/` in Git Bash, create `backend/.env` from `backend/.env.example`
and set `GEMINI_API_KEY` there if you want Gemini features, or pass environment
variables directly:

```sh
CORS_ORIGINS="http://localhost:8080,http://127.0.0.1:8080" \
  .venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

From `backend/` in PowerShell:

```powershell
$env:CORS_ORIGINS = "http://localhost:8080,http://127.0.0.1:8080"
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The API starts at `http://127.0.0.1:8000`. Interactive docs are at `/docs`.

## Endpoints

### `GET /health`

Returns HTTP 200 when the model is loaded:

```json
{
  "status": "healthy",
  "model_loaded": true,
  "supported_emotions": ["anger", "fear", "joy", "love", "sadness", "surprise"]
}
```

Returns HTTP 503 with `status: "unhealthy"`, `model_loaded: false`, and an
empty list when the model is unavailable.

### `GET /status`

Returns HTTP 200 with safe service status details:

```json
{
  "backend": {
    "status": "green",
    "reachable": true,
    "model_loaded": true,
    "last_checked_at": "2026-12-17T12:00:00Z",
    "message": "FastAPI is reachable and the ML model is loaded."
  },
  "gemini": {
    "status": "yellow",
    "configured": false,
    "connection_verified": false,
    "connection_status": "not_configured",
    "model": "gemini-3.5-flash-lite",
    "last_successful_check": null,
    "last_checked_at": null,
    "message": "Gemini is not configured on this server."
  },
  "checked_at": "2026-12-17T12:00:00Z"
}
```

Colors: green means reachable and operational, yellow means not configured,
not yet verified, or degraded, and red means unavailable or check failed.
Backend status is yellow when FastAPI is reachable but the ML model is not
loaded. Gemini status is verified with a lightweight probe and cached for 60
seconds; successful and failed Gemini calls also update the cached state. If
Gemini is not configured, no provider request is made. Responses never include
API keys, stack traces, or internal paths.

### `POST /gemini/correct`

Request body:

```json
{"text": "I is very happy today!"}
```

Success response:

```json
{
  "original_sentence": "I is very happy today!",
  "corrected_sentence": "I am very happy today!",
  "correction_needed": true
}
```

Gemini corrects spelling, grammar, and readability while preserving meaning,
emotion, and emotional intensity. It must not invent or add emotional words.
The frontend never silently replaces user input: the user accepts or rejects
the suggestion. Accepting sends the accepted sentence to `/predict`.

### `POST /gemini/analyze`

Request body:

```json
{"text": "I am so happy today!"}
```

Success response:

```json
{
  "analyzed_sentence": "I am so happy today!",
  "predicted_emotion": "joy",
  "explanation": "The speaker directly says they are happy.",
  "confidence": "high",
  "disclaimer": "AI-assisted interpretation, not a verified fact."
}
```

`predicted_emotion` is one of `anger`, `fear`, `joy`, `love`, `sadness`, or
`surprise`. `confidence` is `low`, `medium`, or `high`. Gemini never returns
numeric probabilities or percentages. The existing trained ML model remains
the primary classifier; Gemini's result is separate and labeled as an
AI-assisted interpretation. Provider responses are validated against the
expected schema, and malformed or invalid output is rejected.

### Gemini error handling and rate limits

| Code | Meaning |
| --- | --- |
| 422 | Invalid JSON, missing/unexpected fields, empty text, text over 500 characters, or no ASCII letter. |
| 413 | Request body is larger than the configured limit. |
| 503 | Gemini API key is missing/not configured, or authentication failed on the server. |
| 429 | Gemini quota/rate limit reached, or the local request limit was exceeded. |
| 504 | Gemini request timed out. |
| 502 | Gemini provider/network error or an unexpected/invalid Gemini response. |

Both Gemini endpoints share an in-process sliding-window limit of 10 requests
per minute per client IP by default (see `SlidingWindowRateLimiter`), with a
`Retry-After` header on 429. The limit is per process; production deployments
with multiple workers or replicas should also configure a shared rate limit at
the edge/proxy. Requests use a 10 second timeout and SDK retries are disabled.
Logs include only fixed error categories or exception type names, never the
API key or user text. Outgoing provider requests are not stored by Gemini
(`store=False`), and raw provider exceptions are never returned to clients.

### `POST /predict`

Request body:

```json
{"text": "I am feeling extremely happy today!"}
```

Success response (actual scores come from the model and are rounded to six
decimals):

```json
{
  "predicted_emotion": "joy",
  "scores": {
    "anger": 0.006189,
    "fear": 0.007923,
    "joy": 0.886959,
    "love": 0.010848,
    "sadness": 0.086714,
    "surprise": 0.001367
  }
}
```

Error codes:

| Code | Meaning |
| --- | --- |
| 422 | Invalid JSON, missing/unexpected fields, text outside 1-500 characters, or no ASCII letter. |
| 413 | Request body is larger than the configured limit. |
| 503 | Model is unavailable. |
| 500 | Prediction failed or the model returned an invalid response. |

The service checks probability shape, finite values, range 0-1, score sum, and
agreement between `predict()` and the highest probability. Public errors do not
include file paths, stack traces, or model details. User text is not logged.

## curl examples

```sh
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/status

curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I am feeling extremely happy today!"}'

curl -X POST http://127.0.0.1:8000/gemini/correct \
  -H "Content-Type: application/json" \
  -d '{"text": "I is very happy today!"}'

curl -X POST http://127.0.0.1:8000/gemini/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "I am so happy today!"}'
```

## Tests

From `backend/`:

```sh
.venv/Scripts/python.exe -m pip install -r requirements-dev.txt
.venv/Scripts/python.exe -m pytest
```

The tests use the real exported model for model and endpoint checks. They also
test input errors, the body-size limit, CORS, unavailable model startup,
invalid model output handling, Gemini settings and local `.env` loading, mocked
Gemini correction/analysis/success/error/timeout/quota/invalid-key/invalid-output
paths, status reporting and caching, rate limiting, key-safe errors/logging,
and ML prediction continuity when Gemini is unavailable.

A real Google Gemini API integration test is opt-in and skipped by default. To
run it after setting a real key on the backend (environment variable or
`backend/.env`):

```sh
RUN_REAL_GEMINI_TEST=1 .venv/Scripts/python.exe -m pytest -q tests/test_gemini.py -k real_gemini
```

Do not claim the real integration test passed if only mocked tests ran.
