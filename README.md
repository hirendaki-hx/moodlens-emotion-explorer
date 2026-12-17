# MoodLens

React + Tailwind emotion analysis frontend. The existing Python FastAPI model is owned and deployed separately; this project does not train, replace, or simulate it.

## Run

```sh
bun install
bun run dev
```

## Connect FastAPI

Set the public build-time environment variable `VITE_API_BASE_URL` to your deployed FastAPI origin, without `/predict` (for example, your own HTTPS API domain). For local development copy `.env.example` to `.env` and set that value. Restart development after changing it; rebuild/re-publish for production changes. An empty value uses same-origin `/predict` and will show an error unless that endpoint is actually provided.

The frontend sends `POST {base}/predict` with JSON `{ "text": "your sentence" }` and expects `predicted_emotion` plus all six decimal scores between 0 and 1. Configure FastAPI CORS to allow your frontend's preview and published origins and the POST method with Content-Type. A public HTTPS frontend needs a publicly reachable HTTPS API, not a localhost URL.

Inputs are trimmed, required, and limited to 500 characters. Responses are validated, scores converted to percentages and sorted descending. Failed requests never produce a prediction. The API must also validate incoming input on its side. Requests time out after 30 seconds, and duplicate submissions are prevented.

## Tests

```sh
bun run test -- --maxWorkers=2
```

The test fixtures exercise the API contract only; no demo model or sample prediction is shipped to users.
