# MoodLens

- [x] Create the reference-matched interface and informational pages.
- [x] Integrate configurable FastAPI predictions with validation and honest error states.
- [x] Build FastAPI backend (`GET /health`, `GET /status`, `POST /predict`, `POST /gemini/correct`, `POST /gemini/analyze`) with independent ML model loading.
- [x] Add optional Google Gemini AI assistant (grammar correction & independent second opinion) and live service status indicators.
- [x] Package `emotion_model/` inside `backend/` and add Vercel deployment configurations (`vercel.json`, `backend/pyproject.toml`).
- [x] Verify frontend tests, backend tests, ESLint, and production build.
- [ ] Push to GitHub, deploy Frontend & Backend projects to Vercel, and configure production environment variables (`VITE_API_BASE_URL`, `CORS_ORIGINS`, `GEMINI_API_KEY`).
