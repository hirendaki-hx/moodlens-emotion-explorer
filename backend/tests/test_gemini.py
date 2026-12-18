from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import (
    ConfigurationError,
    DEFAULT_GEMINI_MODEL,
    LABELS_PATH,
    MODEL_PATH,
    SUPPORTED_EMOTIONS,
    Settings,
    load_settings,
)
from app.gemini_service import (
    AI_DISCLAIMER,
    AnalysisOutput,
    CorrectionOutput,
    DEFAULT_GEMINI_REQUEST_TIMEOUT_SECONDS,
    GeminiAuthError,
    GeminiNetworkError,
    GeminiNotConfiguredError,
    GeminiProviderError,
    GeminiQuotaError,
    GeminiService,
    GeminiTimeoutError,
    GoogleGenAIProvider,
    InvalidGeminiResponseError,
)
from app.main import create_app
from app.rate_limit import SlidingWindowRateLimiter

ALLOWED_ORIGIN = "https://frontend.example"
TEST_KEY = "test-gemini-secret-key-never-expose-12345"
BASE_TIME = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)


class FakeProvider:
    def __init__(
        self,
        *,
        text_output: str = "OK",
        structured_outputs: list[str] | None = None,
    ) -> None:
        self.text_output = text_output
        self.structured_outputs = list(structured_outputs or [])
        self.text_error: Exception | None = None
        self.structured_error: Exception | None = None
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def generate_text(self, **kwargs: Any) -> str:
        self.calls.append(("text", kwargs))
        if self.text_error is not None:
            raise self.text_error
        return self.text_output

    def generate_structured(self, **kwargs: Any) -> str:
        self.calls.append(("structured", kwargs))
        if self.structured_error is not None:
            raise self.structured_error
        if not self.structured_outputs:
            raise AssertionError("No fake structured output queued.")
        return self.structured_outputs.pop(0)


class FakeInteraction:
    def __init__(self, output_text: str) -> None:
        self.output_text = output_text


class FakeInteractions:
    def __init__(self, *, output_text: str = "OK", error: Exception | None = None) -> None:
        self.output_text = output_text
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> FakeInteraction:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return FakeInteraction(self.output_text)


class FakeSdkClient:
    def __init__(self, *, output_text: str = "OK", error: Exception | None = None) -> None:
        self.interactions = FakeInteractions(output_text=output_text, error=error)


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "model_path": MODEL_PATH,
        "labels_path": LABELS_PATH,
        "cors_origins": (ALLOWED_ORIGIN,),
        "max_request_body_bytes": 8192,
        "gemini_rate_limit_per_minute": 10,
        "gemini_status_cache_seconds": 60,
    }
    values.update(overrides)
    return Settings(**values)


def build_service(
    *,
    api_key: str | None = TEST_KEY,
    provider: FakeProvider | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
    cache_seconds: float = 60.0,
    now: Any = None,
    monotonic: Any = None,
) -> GeminiService:
    return GeminiService(
        api_key=api_key,
        model=model,
        provider=provider,
        status_cache_seconds=cache_seconds,
        now=now,
        monotonic=monotonic,
    )


@contextmanager
def client_with(
    service: GeminiService,
    *,
    rate_limit: int = 10,
    extra_settings: dict[str, Any] | None = None,
) -> Iterator[tuple[TestClient, Any]]:
    overrides: dict[str, Any] = {"gemini_rate_limit_per_minute": rate_limit}
    if extra_settings:
        overrides.update(extra_settings)
    application = create_app(settings=make_settings(**overrides))
    with TestClient(application) as client:
        application.state.gemini_service = service
        yield client, application


def correction_output(corrected: str, needed: bool) -> str:
    return json.dumps(
        {"corrected_sentence": corrected, "correction_needed": needed}
    )


def analysis_output(
    emotion: str = "joy",
    explanation: str = "The speaker directly describes feeling happy.",
    confidence: str = "high",
) -> str:
    return json.dumps(
        {
            "predicted_emotion": emotion,
            "explanation": explanation,
            "confidence": confidence,
        }
    )


# ---------------------------------------------------------------------------
# Settings and local dotenv loading
# ---------------------------------------------------------------------------


def test_load_settings_reads_dotenv_and_process_env_overrides(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "# local settings\n"
        "CORS_ORIGINS=http://localhost:8080,http://127.0.0.1:8080\n"
        "GEMINI_API_KEY='dotenv-test-key-value'\n"
        "export GEMINI_MODEL=gemini-3.8-flash\n",
        encoding="utf-8",
    )
    for name in (
        "CORS_ORIGINS",
        "MAX_REQUEST_BODY_BYTES",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)

    settings = load_settings(dotenv_path=dotenv_file)
    assert settings.gemini_api_key == "dotenv-test-key-value"
    assert settings.gemini_model == "gemini-3.8-flash"
    assert settings.cors_origins == (
        "http://localhost:8080",
        "http://127.0.0.1:8080",
    )
    assert "dotenv-test-key-value" not in repr(settings)

    monkeypatch.setenv("GEMINI_MODEL", "gemini-process-override")
    monkeypatch.setenv("GEMINI_API_KEY", "process-test-key-value")
    overridden = load_settings(dotenv_path=dotenv_file)
    assert overridden.gemini_model == "gemini-process-override"
    assert overridden.gemini_api_key == "process-test-key-value"
    assert "process-test-key-value" not in repr(overridden)


def test_explicit_environ_bypasses_local_dotenv(tmp_path: Any) -> None:
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text("GEMINI_API_KEY=dotenv-should-not-be-read\n", encoding="utf-8")
    settings = load_settings({}, dotenv_path=dotenv_file)
    assert settings.gemini_api_key is None
    assert settings.gemini_model == DEFAULT_GEMINI_MODEL


def test_dotenv_rejects_invalid_line_without_echoing_contents(
    tmp_path: Any,
) -> None:
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text("NOT A VALID LINE super-secret-value\n", encoding="utf-8")
    with pytest.raises(ConfigurationError) as exc_info:
        load_settings(dotenv_path=dotenv_file)
    assert "line 1" in str(exc_info.value)
    assert "super-secret-value" not in str(exc_info.value)


def test_gemini_settings_defaults_and_validation() -> None:
    settings = load_settings({})
    assert settings.gemini_api_key is None
    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert settings.gemini_status_cache_seconds == 60
    assert settings.gemini_rate_limit_per_minute == 10

    blank = load_settings({"GEMINI_API_KEY": "   ", "GEMINI_MODEL": "   "})
    assert blank.gemini_api_key is None
    assert blank.gemini_model == DEFAULT_GEMINI_MODEL

    for value in ("bad model", "models/gemini", "gemini@latest", "a" * 81):
        with pytest.raises(ConfigurationError):
            load_settings({"GEMINI_MODEL": value})
    with pytest.raises(ConfigurationError):
        load_settings({"GEMINI_API_KEY": "k" * 4097})


# ---------------------------------------------------------------------------
# Provider adapter and error mapping
# ---------------------------------------------------------------------------


def test_provider_uses_interactions_api_with_structured_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class DummyClient:
        def __init__(self, *, api_key: str, http_options: Any) -> None:
            captured["api_key"] = api_key
            captured["http_options"] = http_options

    import google.genai as genai_module

    monkeypatch.setattr(genai_module, "Client", DummyClient)
    provider = GoogleGenAIProvider("test-key", DEFAULT_GEMINI_MODEL)

    http_options = captured["http_options"]
    assert http_options.timeout == int(
        DEFAULT_GEMINI_REQUEST_TIMEOUT_SECONDS * 1000
    )
    assert http_options.retry_options.attempts == 1

    fake_client = FakeSdkClient(output_text="OK")
    adapter = GoogleGenAIProvider(
        "test-key", DEFAULT_GEMINI_MODEL, client=fake_client
    )
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    text = adapter.generate_text(
        model=DEFAULT_GEMINI_MODEL,
        prompt="Reply with OK.",
        system_instruction="Reply with OK.",
        max_output_tokens=8,
    )
    assert text == "OK"
    text_call = fake_client.interactions.calls[0]
    assert text_call["model"] == DEFAULT_GEMINI_MODEL
    assert text_call["store"] is False
    assert text_call["automatic_continuation"] is False
    assert text_call["generation_config"] == {
        "temperature": 0.0,
        "max_output_tokens": 8,
    }
    assert text_call["timeout"] == DEFAULT_GEMINI_REQUEST_TIMEOUT_SECONDS
    assert "response_format" not in text_call

    structured = adapter.generate_structured(
        model="gemini-custom",
        prompt="Return JSON.",
        system_instruction="Be careful.",
        schema=schema,
        max_output_tokens=256,
    )
    assert structured == fake_client.interactions.output_text
    structured_call = fake_client.interactions.calls[1]
    assert structured_call["model"] == "gemini-custom"
    assert structured_call["response_format"] == {
        "type": "text",
        "mime_type": "application/json",
        "schema": schema,
    }
    assert structured_call["generation_config"]["temperature"] == 0.0
    assert structured_call["store"] is False
    assert structured_call["automatic_continuation"] is False


def test_provider_rejects_empty_output_as_invalid_response() -> None:
    adapter = GoogleGenAIProvider(
        "test-key", DEFAULT_GEMINI_MODEL, client=FakeSdkClient(output_text="   ")
    )
    with pytest.raises(InvalidGeminiResponseError):
        adapter.generate_text(
            model=DEFAULT_GEMINI_MODEL,
            prompt="Reply with OK.",
            system_instruction="Reply with OK.",
            max_output_tokens=8,
        )


@pytest.mark.parametrize(
    ("raw_error", "expected_error"),
    [
        (
            __import__("httpx2").TimeoutException("raw-secret-detail"),
            GeminiTimeoutError,
        ),
        (
            __import__("httpx2").ConnectError("raw-secret-detail"),
            GeminiNetworkError,
        ),
        (
            __import__("google.genai.errors", fromlist=["APIError"]).APIError(
                400,
                {
                    "error": {
                        "code": 400,
                        "message": "API key not valid. raw-secret-detail",
                        "status": "INVALID_ARGUMENT",
                    }
                },
            ),
            GeminiAuthError,
        ),
        (
            __import__("google.genai.errors", fromlist=["APIError"]).APIError(
                401,
                {
                    "error": {
                        "code": 401,
                        "message": "raw-secret-detail",
                        "status": "UNAUTHENTICATED",
                    }
                },
            ),
            GeminiAuthError,
        ),
        (
            __import__("google.genai.errors", fromlist=["APIError"]).APIError(
                429,
                {
                    "error": {
                        "code": 429,
                        "message": "raw-secret-detail",
                        "status": "RESOURCE_EXHAUSTED",
                    }
                },
            ),
            GeminiQuotaError,
        ),
        (
            __import__("google.genai.errors", fromlist=["APIError"]).APIError(
                503,
                {
                    "error": {
                        "code": 503,
                        "message": "raw-secret-detail",
                        "status": "UNAVAILABLE",
                    }
                },
            ),
            GeminiProviderError,
        ),
        (RuntimeError("raw-secret-detail"), GeminiProviderError),
    ],
)
def test_provider_maps_sdk_and_transport_errors_safely(
    raw_error: Exception, expected_error: type[Exception]
) -> None:
    adapter = GoogleGenAIProvider(
        "test-key", DEFAULT_GEMINI_MODEL, client=FakeSdkClient(error=raw_error)
    )
    with pytest.raises(expected_error) as exc_info:
        adapter.generate_structured(
            model=DEFAULT_GEMINI_MODEL,
            prompt="hello",
            system_instruction="hi",
            schema={"type": "object"},
            max_output_tokens=16,
        )
    assert "raw-secret-detail" not in str(exc_info.value)
    assert "test-key" not in str(exc_info.value)


# ---------------------------------------------------------------------------
# /status endpoint and caching
# ---------------------------------------------------------------------------


def test_status_reports_backend_and_unconfigured_gemini() -> None:
    service = build_service(api_key=None)
    with client_with(service) as (client, _):
        response = client.get("/status")
        assert response.status_code == 200
        body = response.json()

    assert body["backend"]["status"] == "green"
    assert body["backend"]["reachable"] is True
    assert body["backend"]["model_loaded"] is True
    assert body["backend"]["message"] == (
        "FastAPI is reachable and the ML model is loaded."
    )
    assert set(body["backend"]) == {
        "status",
        "reachable",
        "model_loaded",
        "last_checked_at",
        "message",
    }
    gemini = body["gemini"]
    assert gemini == {
        "status": "yellow",
        "configured": False,
        "connection_verified": False,
        "connection_status": "not_configured",
        "model": DEFAULT_GEMINI_MODEL,
        "last_successful_check": None,
        "last_checked_at": None,
        "message": "Gemini is not configured on this server.",
    }
    assert body["checked_at"]


def test_status_probe_success_cache_expiry_and_recovery() -> None:
    clock = {"t": 100.0}

    def now_fn() -> datetime:
        return BASE_TIME + timedelta(seconds=clock["t"] - 100.0)

    provider = FakeProvider(text_output="OK")
    service = build_service(
        provider=provider,
        cache_seconds=60.0,
        now=now_fn,
        monotonic=lambda: clock["t"],
    )
    with client_with(service) as (client, _):
        first = client.get("/status").json()["gemini"]
        assert first["status"] == "green"
        assert first["configured"] is True
        assert first["connection_verified"] is True
        assert first["connection_status"] == "verified"
        assert first["last_successful_check"] == BASE_TIME.isoformat().replace(
            "+00:00", "Z"
        )
        assert first["last_checked_at"] == first["last_successful_check"]
        assert len([c for c in provider.calls if c[0] == "text"]) == 1

        clock["t"] = 130.0
        cached = client.get("/status").json()["gemini"]
        assert cached["status"] == "green"
        assert cached["last_checked_at"] == first["last_checked_at"]
        assert len([c for c in provider.calls if c[0] == "text"]) == 1

        clock["t"] = 161.0
        provider.text_error = GeminiTimeoutError()
        failed = client.get("/status").json()["gemini"]
        assert failed["status"] == "red"
        assert failed["connection_verified"] is False
        assert failed["connection_status"] == "error"
        assert failed["last_successful_check"] == first["last_successful_check"]
        assert failed["last_checked_at"] == (
            BASE_TIME + timedelta(seconds=61)
        ).isoformat().replace("+00:00", "Z")
        assert "timed out" in failed["message"]
        assert len([c for c in provider.calls if c[0] == "text"]) == 2

        clock["t"] = 170.0
        cached_failure = client.get("/status").json()["gemini"]
        assert cached_failure["status"] == "red"
        assert len([c for c in provider.calls if c[0] == "text"]) == 2

        provider.text_error = None
        clock["t"] = 222.0
        recovered = client.get("/status").json()["gemini"]
        assert recovered["status"] == "green"
        assert recovered["connection_verified"] is True
        assert recovered["last_successful_check"] == (
            BASE_TIME + timedelta(seconds=122)
        ).isoformat().replace("+00:00", "Z")
        assert len([c for c in provider.calls if c[0] == "text"]) == 3
        assert TEST_KEY not in json.dumps(recovered)


@pytest.mark.parametrize(
    ("error", "expected_fragment"),
    [
        (GeminiTimeoutError(), "timed out"),
        (GeminiAuthError(), "authentication failed"),
        (GeminiQuotaError(), "quota or rate limit"),
        (GeminiProviderError(), "returned an error"),
        (GeminiNetworkError(), "could not be reached"),
        (InvalidGeminiResponseError(), "unexpected response"),
        (GeminiProviderError(status_message="Gemini could not be initialized on the server."), "could not be initialized"),
    ],
)
def test_status_reports_gemini_probe_failure_as_red(
    error: Exception, expected_fragment: str
) -> None:
    provider = FakeProvider()
    provider.text_error = error
    service = build_service(provider=provider)
    with client_with(service) as (client, _):
        response = client.get("/status")
        assert response.status_code == 200
        body = response.json()

    assert body["backend"]["status"] == "green"
    gemini = body["gemini"]
    assert gemini["status"] == "red"
    assert gemini["configured"] is True
    assert gemini["connection_verified"] is False
    assert gemini["connection_status"] == "error"
    assert gemini["last_successful_check"] is None
    assert gemini["last_checked_at"] is not None
    assert expected_fragment in gemini["message"]
    assert TEST_KEY not in response.text
    assert "Traceback" not in response.text


def test_status_when_backend_model_is_unavailable() -> None:
    provider = FakeProvider(text_output="OK")
    service = build_service(provider=provider)
    extra_settings = {"model_path": MODEL_PATH.parent / "missing-model.pkl"}
    with client_with(service, extra_settings=extra_settings) as (client, _):
        response = client.get("/status")
        assert response.status_code == 200
        body = response.json()

        health = client.get("/health")
        assert health.status_code == 503
        prediction = client.post("/predict", json={"text": "I feel happy."})
        assert prediction.status_code == 503
        assert prediction.json() == {"detail": "Model is unavailable."}

    assert body["backend"]["status"] == "yellow"
    assert body["backend"]["reachable"] is True
    assert body["backend"]["model_loaded"] is False
    assert "not loaded" in body["backend"]["message"]
    assert body["gemini"]["status"] == "green"
    for response_text in (response.text, health.text, prediction.text):
        assert "missing-model.pkl" not in response_text
        assert "emotion_model" not in response_text
        assert "Traceback" not in response_text


def test_status_when_gemini_service_missing_from_app_state() -> None:
    application = create_app(settings=make_settings())
    with TestClient(application) as client:
        application.state.gemini_service = None
        response = client.get("/status")
        assert response.status_code == 200
        body = response.json()
    assert body["gemini"]["status"] == "yellow"
    assert body["gemini"]["configured"] is False
    assert body["gemini"]["connection_status"] == "not_configured"
    assert body["gemini"]["last_successful_check"] is None


def test_successful_gemini_call_updates_status_cache_without_probe() -> None:
    clock = {"t": 10.0}

    def now_fn() -> datetime:
        return BASE_TIME + timedelta(seconds=clock["t"] - 10.0)

    provider = FakeProvider(
        structured_outputs=[correction_output("I am happy today!", True)]
    )
    service = build_service(
        provider=provider,
        cache_seconds=60.0,
        now=now_fn,
        monotonic=lambda: clock["t"],
    )
    with client_with(service) as (client, _):
        corrected = client.post(
            "/gemini/correct", json={"text": "I is happy today!"}
        )
        assert corrected.status_code == 200
        provider.text_error = GeminiTimeoutError()
        status = client.get("/status").json()["gemini"]
        assert status["status"] == "green"
        assert status["connection_verified"] is True
        assert status["last_successful_check"] == BASE_TIME.isoformat().replace(
            "+00:00", "Z"
        )
        assert len([c for c in provider.calls if c[0] == "text"]) == 0

        clock["t"] = 71.0
        after_expiry = client.get("/status").json()["gemini"]
        assert after_expiry["status"] == "red"
        assert len([c for c in provider.calls if c[0] == "text"]) == 1


# ---------------------------------------------------------------------------
# Grammar correction endpoint
# ---------------------------------------------------------------------------


def test_correct_success_returns_original_corrected_and_needed_flag() -> None:
    provider = FakeProvider(
        structured_outputs=[correction_output("I am very happy today!", True)]
    )
    service = build_service(provider=provider)
    with client_with(service) as (client, _):
        response = client.post(
            "/gemini/correct", json={"text": "  I is very happy today!  "}
        )
    assert response.status_code == 200
    assert response.json() == {
        "original_sentence": "I is very happy today!",
        "corrected_sentence": "I am very happy today!",
        "correction_needed": True,
    }
    assert TEST_KEY not in response.text

    kind, call = provider.calls[-1]
    assert kind == "structured"
    assert call["model"] == DEFAULT_GEMINI_MODEL
    assert call["schema"] == CorrectionOutput.model_json_schema()
    assert call["max_output_tokens"] == 512
    assert json.dumps({"sentence": "I is very happy today!"}) in call["prompt"]
    instruction = call["system_instruction"]
    assert "Preserve the original meaning" in instruction
    assert "Never invent emotions" in instruction
    assert "never add emotional words" in instruction


def test_correct_reports_no_change_without_silently_editing_original() -> None:
    original = "I am happy today!"
    provider = FakeProvider(structured_outputs=[correction_output(original, False)])
    service = build_service(provider=provider)
    with client_with(service) as (client, _):
        response = client.post("/gemini/correct", json={"text": original})
    assert response.status_code == 200
    assert response.json() == {
        "original_sentence": original,
        "corrected_sentence": original,
        "correction_needed": False,
    }


@pytest.mark.parametrize(
    "raw_output",
    [
        "not json",
        json.dumps(["I am happy today!"]),
        json.dumps(
            {"corrected_sentence": "I am happy today!", "correction_needed": "true"}
        ),
        json.dumps({"corrected_sentence": "I am happy today!"}),
        json.dumps({"correction_needed": True}),
        json.dumps({"corrected_sentence": "", "correction_needed": True}),
        json.dumps({"corrected_sentence": "   ", "correction_needed": True}),
        json.dumps({"corrected_sentence": "a" * 501, "correction_needed": True}),
        json.dumps({"corrected_sentence": "12345 !!!", "correction_needed": True}),
        json.dumps(
            {
                "corrected_sentence": "I am happy today!",
                "correction_needed": True,
                "extra": "value",
            }
        ),
        json.dumps({"corrected_sentence": "I am happy today!", "correction_needed": False}),
        json.dumps({"corrected_sentence": "I am happy!", "correction_needed": False}),
    ],
)
def test_correct_rejects_invalid_gemini_output(raw_output: str) -> None:
    provider = FakeProvider(structured_outputs=[raw_output])
    service = build_service(provider=provider)
    with client_with(service) as (client, _):
        response = client.post(
            "/gemini/correct", json={"text": "I is happy today!"}
        )
    assert response.status_code == 502
    assert response.json() == {"detail": "Gemini returned an unexpected response."}
    assert TEST_KEY not in response.text
    assert "Traceback" not in response.text


# ---------------------------------------------------------------------------
# Independent Gemini emotion interpretation endpoint
# ---------------------------------------------------------------------------


def test_analyze_success_has_six_class_label_explanation_and_confidence() -> None:
    provider = FakeProvider(
        structured_outputs=[
            analysis_output(
                emotion="joy",
                explanation="The speaker directly says they are happy.",
                confidence="high",
            )
        ]
    )
    service = build_service(provider=provider)
    with client_with(service) as (client, _):
        response = client.post(
            "/gemini/analyze", json={"text": "I am so happy today!"}
        )
    assert response.status_code == 200
    assert response.json() == {
        "analyzed_sentence": "I am so happy today!",
        "predicted_emotion": "joy",
        "explanation": "The speaker directly says they are happy.",
        "confidence": "high",
        "disclaimer": AI_DISCLAIMER,
    }
    assert "scores" not in response.text
    assert "probabilities" not in response.text
    assert TEST_KEY not in response.text

    kind, call = provider.calls[-1]
    assert kind == "structured"
    assert call["schema"] == AnalysisOutput.model_json_schema()
    assert call["max_output_tokens"] == 256
    instruction = call["system_instruction"]
    assert "Do not provide numeric probabilities" in instruction
    for emotion in SUPPORTED_EMOTIONS:
        assert emotion in instruction
    assert json.dumps({"sentence": "I am so happy today!"}) in call["prompt"]


@pytest.mark.parametrize(
    "raw_output",
    [
        "not json",
        json.dumps(["joy"]),
        json.dumps(
            {
                "predicted_emotion": "happiness",
                "explanation": "The speaker is happy.",
                "confidence": "high",
            }
        ),
        json.dumps(
            {
                "predicted_emotion": "JOY",
                "explanation": "The speaker is happy.",
                "confidence": "high",
            }
        ),
        json.dumps(
            {
                "predicted_emotion": "joy",
                "explanation": "The speaker is happy.",
                "confidence": "very high",
            }
        ),
        json.dumps(
            {
                "predicted_emotion": "joy",
                "explanation": "",
                "confidence": "high",
            }
        ),
        json.dumps(
            {
                "predicted_emotion": "joy",
                "explanation": "x" * 501,
                "confidence": "high",
            }
        ),
        json.dumps(
            {
                "predicted_emotion": "joy",
                "explanation": "I am 87% sure the speaker is happy.",
                "confidence": "high",
            }
        ),
        json.dumps(
            {
                "predicted_emotion": "joy",
                "explanation": "I am 0.87 certain.",
                "confidence": "high",
            }
        ),
        json.dumps(
            {
                "predicted_emotion": "joy",
                "explanation": "The speaker is happy.",
                "confidence": "high",
                "scores": {"joy": 0.9},
            }
        ),
        json.dumps(
            {
                "predicted_emotion": "joy",
                "explanation": 123,
                "confidence": "high",
            }
        ),
    ],
)
def test_analyze_rejects_invalid_gemini_output(raw_output: str) -> None:
    provider = FakeProvider(structured_outputs=[raw_output])
    service = build_service(provider=provider)
    with client_with(service) as (client, _):
        response = client.post(
            "/gemini/analyze", json={"text": "I am so happy today!"}
        )
    assert response.status_code == 502
    assert response.json() == {"detail": "Gemini returned an unexpected response."}
    assert TEST_KEY not in response.text
    assert "Traceback" not in response.text


# ---------------------------------------------------------------------------
# Missing key, provider errors, and ML continuity
# ---------------------------------------------------------------------------


def test_missing_api_key_returns_safe_503_for_both_endpoints() -> None:
    service = build_service(api_key=None)
    with client_with(service) as (client, _):
        status = client.get("/status")
        correct = client.post(
            "/gemini/correct", json={"text": "I is happy today!"}
        )
        analyze = client.post(
            "/gemini/analyze", json={"text": "I am happy today!"}
        )
    assert status.status_code == 200
    assert status.json()["gemini"]["status"] == "yellow"
    for response in (correct, analyze):
        assert response.status_code == 503
        assert response.json() == {"detail": "Gemini is not configured."}
        assert "GEMINI" not in response.text
        assert "Traceback" not in response.text


@pytest.mark.parametrize(
    ("error", "expected_status", "expected_detail"),
    [
        (
            GeminiAuthError(),
            503,
            "Gemini authentication failed on the server.",
        ),
        (
            GeminiQuotaError(),
            429,
            "Gemini rate limit or quota was reached. Try again later.",
        ),
        (
            GeminiTimeoutError(),
            504,
            "Gemini took too long to respond. Try again.",
        ),
        (
            GeminiProviderError(),
            502,
            "Gemini is temporarily unavailable.",
        ),
        (
            GeminiNetworkError(),
            502,
            "Gemini is temporarily unavailable.",
        ),
        (
            InvalidGeminiResponseError(),
            502,
            "Gemini returned an unexpected response.",
        ),
    ],
)
def test_correct_maps_provider_errors_and_updates_status(
    error: Exception, expected_status: int, expected_detail: str
) -> None:
    provider = FakeProvider()
    provider.structured_error = error
    service = build_service(provider=provider)
    with client_with(service) as (client, _):
        response = client.post(
            "/gemini/correct", json={"text": "I is happy today!"}
        )
        status = client.get("/status")
    assert response.status_code == expected_status
    assert response.json() == {"detail": expected_detail}
    assert TEST_KEY not in response.text
    assert status.status_code == 200
    gemini = status.json()["gemini"]
    assert gemini["status"] == "red"
    assert gemini["connection_verified"] is False
    assert gemini["last_successful_check"] is None
    assert TEST_KEY not in status.text


def test_analyze_quota_error_returns_safe_429() -> None:
    provider = FakeProvider()
    provider.structured_error = GeminiQuotaError()
    service = build_service(provider=provider)
    with client_with(service) as (client, _):
        response = client.post(
            "/gemini/analyze", json={"text": "I am happy today!"}
        )
    assert response.status_code == 429
    assert response.json() == {
        "detail": "Gemini rate limit or quota was reached. Try again later."
    }


def test_predict_still_works_when_gemini_is_not_configured() -> None:
    service = build_service(api_key=None)
    with client_with(service) as (client, _):
        response = client.post(
            "/predict", json={"text": "I am feeling extremely happy today!"}
        )
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_emotion"] == "joy"
    assert body["scores"]["joy"] == pytest.approx(0.886959, abs=1e-6)


def test_predict_still_works_when_gemini_is_unavailable() -> None:
    provider = FakeProvider()
    provider.structured_error = GeminiTimeoutError()
    provider.text_error = GeminiTimeoutError()
    service = build_service(provider=provider)
    with client_with(service) as (client, _):
        gemini = client.post(
            "/gemini/correct", json={"text": "I is happy today!"}
        )
        assert gemini.status_code == 504
        status = client.get("/status")
        assert status.status_code == 200
        assert status.json()["gemini"]["status"] == "red"
        predict = client.post(
            "/predict", json={"text": "I am feeling extremely happy today!"}
        )
        health = client.get("/health")
    assert predict.status_code == 200
    assert predict.json()["predicted_emotion"] == "joy"
    assert health.status_code == 200


# ---------------------------------------------------------------------------
# Request validation, body limits, rate limits, logging, and CORS
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "endpoint", ["/gemini/correct", "/gemini/analyze"]
)
@pytest.mark.parametrize(
    ("payload", "expected_detail"),
    [
        ({"text": ""}, "Text must not be empty or whitespace only."),
        ({"text": " \n\t "}, "Text must not be empty or whitespace only."),
        ({"text": "a" * 501}, "Text must be 500 characters or fewer."),
        ({"text": 123}, "Field 'text' must be a string."),
        ({}, "Field 'text' is required."),
        ({"text": "I am happy.", "extra": True}, "Unexpected field in request."),
        (
            {"text": "12345 !!!"},
            "Text must contain at least one ASCII letter.",
        ),
    ],
)
def test_gemini_endpoints_validate_input(
    endpoint: str, payload: dict[str, Any], expected_detail: str
) -> None:
    provider = FakeProvider()
    service = build_service(provider=provider)
    with client_with(service) as (client, _):
        response = client.post(endpoint, json=payload)
    assert response.status_code == 422
    assert response.json() == {"detail": expected_detail}
    assert provider.calls == []
    if len(str(payload.get("text", ""))) > 500:
        assert "a" * 100 not in response.text


@pytest.mark.parametrize(
    "endpoint", ["/gemini/correct", "/gemini/analyze"]
)
def test_gemini_endpoints_reject_malformed_json(endpoint: str) -> None:
    provider = FakeProvider()
    service = build_service(provider=provider)
    with client_with(service) as (client, _):
        response = client.post(
            endpoint,
            content="{not valid json",
            headers={"Content-Type": "application/json"},
        )
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid JSON request body."}
    assert provider.calls == []


@pytest.mark.parametrize(
    "endpoint", ["/gemini/correct", "/gemini/analyze"]
)
def test_gemini_endpoints_keep_body_size_limit(endpoint: str) -> None:
    provider = FakeProvider()
    service = build_service(provider=provider)
    with client_with(service) as (client, _):
        payload = json.dumps({"text": "a" * 9000})
        response = client.post(
            endpoint,
            content=payload,
            headers={"Content-Type": "application/json"},
        )
    assert response.status_code == 413
    assert response.json() == {"detail": "Request body is too large."}
    assert provider.calls == []


def test_gemini_rate_limit_is_enforced_across_both_endpoints() -> None:
    provider = FakeProvider(
        structured_outputs=[correction_output("I am happy today!", True)]
    )
    service = build_service(provider=provider)
    with client_with(service, rate_limit=1) as (client, _):
        first = client.post(
            "/gemini/correct", json={"text": "I is happy today!"}
        )
        second = client.post(
            "/gemini/analyze", json={"text": "I am happy today!"}
        )
        third = client.post(
            "/gemini/correct", json={"text": "I is happy today!"}
        )
    assert first.status_code == 200
    for limited in (second, third):
        assert limited.status_code == 429
        assert limited.json() == {
            "detail": "Too many Gemini requests. Try again later."
        }
        assert int(limited.headers["retry-after"]) >= 1
    assert len(provider.calls) == 1


def test_rate_limiter_window_resets() -> None:
    clock = {"t": 0.0}
    limiter = SlidingWindowRateLimiter(
        2, window_seconds=60.0, monotonic=lambda: clock["t"]
    )
    assert limiter.allow("client") == (True, 0)
    clock["t"] = 1.0
    assert limiter.allow("client") == (True, 0)
    allowed, retry_after = limiter.allow("client")
    assert allowed is False
    assert retry_after == 59

    clock["t"] = 60.0
    assert limiter.allow("client") == (True, 0)
    assert limiter.allow("other-client") == (True, 0)


def test_key_and_user_text_are_not_logged(caplog: pytest.LogCaptureFixture) -> None:
    provider = FakeProvider()
    provider.structured_error = GeminiProviderError()
    service = build_service(provider=provider)
    sentence = "SENSITIVE_USER_SENTENCE_DO_NOT_LOG"
    caplog.set_level(logging.DEBUG)
    with client_with(service) as (client, _):
        response = client.post("/gemini/correct", json={"text": sentence})
        assert response.status_code == 502
        status = client.get("/status")
        assert status.status_code == 200
    assert TEST_KEY not in caplog.text
    assert sentence not in caplog.text


def test_cors_headers_on_status_and_gemini_endpoints() -> None:
    service = build_service(api_key=None)
    with client_with(service) as (client, _):
        status_allowed = client.get(
            "/status", headers={"Origin": ALLOWED_ORIGIN}
        )
        status_denied = client.get(
            "/status", headers={"Origin": "https://other.example"}
        )
        preflight = client.options(
            "/gemini/correct",
            headers={
                "Origin": ALLOWED_ORIGIN,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        gemini_denied = client.post(
            "/gemini/correct",
            json={"text": "I am happy today!"},
            headers={"Origin": "https://other.example"},
        )
    assert status_allowed.status_code == 200
    assert status_allowed.headers.get("access-control-allow-origin") == ALLOWED_ORIGIN
    assert "access-control-allow-origin" not in status_denied.headers
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == ALLOWED_ORIGIN
    assert "access-control-allow-origin" not in gemini_denied.headers
    assert TEST_KEY not in status_allowed.text


# ---------------------------------------------------------------------------
# Opt-in real Google Gemini API integration test
# ---------------------------------------------------------------------------


def test_real_gemini_integration_when_enabled() -> None:
    if os.environ.get("RUN_REAL_GEMINI_TEST") != "1":
        pytest.skip(
            "Real Gemini API test is opt-in. Set RUN_REAL_GEMINI_TEST=1 "
            "and GEMINI_API_KEY to enable it."
        )
    settings = load_settings()
    if not settings.gemini_api_key:
        pytest.skip("GEMINI_API_KEY is not configured.")

    service = GeminiService(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
    )
    status = service.get_status()
    assert status.configured is True
    assert status.connection_verified is True
    assert status.status == "green"
    assert status.last_successful_check is not None

    original = "I is very happy today!"
    correction = service.correct(original)
    assert correction.original_sentence == original
    assert correction.corrected_sentence.strip()
    assert isinstance(correction.correction_needed, bool)

    analysis = service.analyze("I am so happy and excited today!")
    assert analysis.analyzed_sentence == "I am so happy and excited today!"
    assert analysis.predicted_emotion in SUPPORTED_EMOTIONS
    assert analysis.explanation.strip()
    assert analysis.confidence in {"low", "medium", "high"}
    assert analysis.disclaimer == AI_DISCLAIMER

    serialized = (
        status.model_dump_json()
        + correction.model_dump_json()
        + analysis.model_dump_json()
    )
    assert settings.gemini_api_key not in serialized
