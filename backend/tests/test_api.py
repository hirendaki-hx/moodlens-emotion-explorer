from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import (
    ConfigurationError,
    LABELS_PATH,
    MODEL_PATH,
    SUPPORTED_EMOTIONS,
    Settings,
    load_settings,
)
from app.main import create_app
from app.model_service import ModelService

ALLOWED_ORIGIN = "https://frontend.example"

LABEL_SENTENCES = {
    "anger": "I am furious and angry about what happened.",
    "fear": "I am terrified and afraid of what might happen.",
    "joy": "I am so happy and joyful today.",
    "love": "I love you with all my heart and I want to spend my life with you.",
    "sadness": "I feel so lonely and sad today.",
    "surprise": "That unexpected twist shocked me completely.",
}


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "model_path": MODEL_PATH,
        "labels_path": LABELS_PATH,
        "cors_origins": (ALLOWED_ORIGIN,),
        "max_request_body_bytes": 8192,
    }
    values.update(overrides)
    return Settings(**values)


@pytest.fixture(scope="module")
def app():
    return create_app(settings=make_settings())


@pytest.fixture(scope="module")
def client(app):
    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_loaded_model(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "model_loaded": True,
        "supported_emotions": list(SUPPORTED_EMOTIONS),
    }


def test_predict_documented_example(client: TestClient) -> None:
    response = client.post(
        "/predict", json={"text": "I am feeling extremely happy today!"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_emotion"] == "joy"
    assert list(body["scores"]) == list(SUPPORTED_EMOTIONS)

    expected = {
        "anger": 0.006189,
        "fear": 0.007923,
        "joy": 0.886959,
        "love": 0.010848,
        "sadness": 0.086714,
        "surprise": 0.001367,
    }
    for label, value in expected.items():
        assert body["scores"][label] == pytest.approx(value, abs=1e-6)
    assert sum(body["scores"].values()) == pytest.approx(1.0, abs=1e-5)
    assert max(body["scores"], key=body["scores"].get) == body["predicted_emotion"]


@pytest.mark.parametrize(("expected_label", "sentence"), LABEL_SENTENCES.items())
def test_all_six_labels_can_be_predicted(
    client: TestClient, expected_label: str, sentence: str
) -> None:
    response = client.post("/predict", json={"text": sentence})
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_emotion"] == expected_label
    assert list(body["scores"]) == list(SUPPORTED_EMOTIONS)
    assert len(body["scores"]) == 6

    scores = body["scores"]
    assert all(
        isinstance(value, (int, float))
        and np.isfinite(value)
        and 0.0 <= value <= 1.0
        for value in scores.values()
    )
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-5)
    assert max(scores, key=scores.get) == body["predicted_emotion"]


def test_predict_trims_surrounding_whitespace_only(client: TestClient) -> None:
    clean = client.post("/predict", json={"text": "I feel good."})
    padded = client.post("/predict", json={"text": " \n\t I feel good. \t \n "})
    assert clean.status_code == 200
    assert padded.status_code == 200
    assert padded.json() == clean.json()


def test_accepts_text_trimmed_to_500_characters(client: TestClient) -> None:
    response = client.post("/predict", json={"text": "  " + ("a" * 500) + "  "})
    assert response.status_code == 200
    body = response.json()
    assert set(body["scores"]) == set(SUPPORTED_EMOTIONS)
    assert sum(body["scores"].values()) == pytest.approx(1.0, abs=1e-5)


def test_rejects_501_character_text(client: TestClient) -> None:
    text = "a" * 501
    response = client.post("/predict", json={"text": text})
    assert response.status_code == 422
    assert response.json()["detail"] == "Text must be 500 characters or fewer."
    assert text not in response.text


@pytest.mark.parametrize(
    "text",
    ["", "   ", "\n\t", "!!!???...", "😄😢😠❤️", "12345 67890"],
    ids=["empty", "spaces", "whitespace", "punctuation", "emoji", "numbers"],
)
def test_rejects_text_without_ascii_letters(client: TestClient, text: str) -> None:
    response = client.post("/predict", json={"text": text})
    assert response.status_code == 422
    body = response.json()
    assert "detail" in body
    assert "scores" not in body
    assert '"input"' not in response.text
    assert "Traceback" not in response.text
    if text.strip() and not text.isascii():
        assert text not in response.text


def test_rejects_unexpected_request_field(client: TestClient) -> None:
    response = client.post(
        "/predict", json={"text": "I feel good.", "unexpected": "value"}
    )
    assert response.status_code == 422
    assert response.json() == {"detail": "Unexpected field in request."}
    assert "unexpected" not in response.text


def test_rejects_missing_text_field(client: TestClient) -> None:
    response = client.post("/predict", json={})
    assert response.status_code == 422
    assert response.json() == {"detail": "Field 'text' is required."}


def test_rejects_non_string_text(client: TestClient) -> None:
    response = client.post("/predict", json={"text": 123})
    assert response.status_code == 422
    assert response.json() == {"detail": "Field 'text' must be a string."}


def test_rejects_invalid_json(client: TestClient) -> None:
    response = client.post(
        "/predict",
        content="{not valid json",
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid JSON request body."}


def test_rejects_oversized_body_and_keeps_cors_header(client: TestClient) -> None:
    payload = json.dumps({"text": "a" * 9000})
    response = client.post(
        "/predict",
        content=payload,
        headers={"Content-Type": "application/json", "Origin": ALLOWED_ORIGIN},
    )
    assert response.status_code == 413
    assert response.json() == {"detail": "Request body is too large."}
    assert response.headers.get("access-control-allow-origin") == ALLOWED_ORIGIN


def test_unavailable_model_returns_safe_503_responses() -> None:
    unavailable_settings = make_settings(
        model_path=MODEL_PATH.parent / "missing-model.pkl",
        cors_origins=(),
    )
    with TestClient(create_app(settings=unavailable_settings)) as unavailable_client:
        health = unavailable_client.get("/health")
        assert health.status_code == 503
        assert health.json() == {
            "status": "unhealthy",
            "model_loaded": False,
            "supported_emotions": [],
        }

        prediction = unavailable_client.post(
            "/predict", json={"text": "I feel good."}
        )
        assert prediction.status_code == 503
        assert prediction.json() == {"detail": "Model is unavailable."}

        combined = health.text + prediction.text
        assert "missing-model.pkl" not in combined
        assert "emotion_model" not in combined
        assert "Traceback" not in combined


class BrokenModel:
    classes_ = np.asarray(SUPPORTED_EMOTIONS, dtype=object)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return np.asarray([[0.5, 0.5]])

    def predict(self, texts: list[str]) -> np.ndarray:
        return np.asarray(["joy"])


def test_invalid_model_response_returns_sanitized_500() -> None:
    application = create_app(settings=make_settings())
    with TestClient(application) as broken_client:
        application.state.model_service = ModelService(
            model=BrokenModel(), labels=SUPPORTED_EMOTIONS
        )
        response = broken_client.post("/predict", json={"text": "I feel good."})
        assert response.status_code == 500
        assert response.json() == {"detail": "Prediction failed."}
        assert "shape" not in response.text
        assert "Traceback" not in response.text


def test_cors_allows_configured_origin(client: TestClient) -> None:
    response = client.get("/health", headers={"Origin": ALLOWED_ORIGIN})
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == ALLOWED_ORIGIN


def test_cors_rejects_unknown_origin(client: TestClient) -> None:
    response = client.get("/health", headers={"Origin": "https://other.example"})
    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers


def test_cors_preflight_allows_post(client: TestClient) -> None:
    response = client.options(
        "/predict",
        headers={
            "Origin": ALLOWED_ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == ALLOWED_ORIGIN


def test_wildcard_cors_origin_is_rejected() -> None:
    with pytest.raises(ConfigurationError):
        load_settings({"CORS_ORIGINS": "*"})
    with pytest.raises(ConfigurationError):
        load_settings({"CORS_ORIGINS": "https://*.example.com"})


@pytest.mark.parametrize(
    "origin",
    [
        "frontend.example",
        "https://example.com/path",
        "ftp://example.com",
        "https://user:pass@example.com",
    ],
)
def test_invalid_cors_origin_is_rejected(origin: str) -> None:
    with pytest.raises(ConfigurationError):
        load_settings({"CORS_ORIGINS": origin})


def test_settings_parse_origins_limits_and_project_paths() -> None:
    settings = load_settings(
        {
            "CORS_ORIGINS": (
                " https://frontend.example/ , http://localhost:5173, "
                "https://frontend.example, "
            ),
            "MAX_REQUEST_BODY_BYTES": "4096",
        }
    )
    assert settings.cors_origins == (
        "https://frontend.example",
        "http://localhost:5173",
    )
    assert settings.max_request_body_bytes == 4096
    assert settings.model_path == MODEL_PATH
    assert settings.labels_path == LABELS_PATH

    for value in ("0", "-1", "abc"):
        with pytest.raises(ConfigurationError):
            load_settings({"MAX_REQUEST_BODY_BYTES": value})
