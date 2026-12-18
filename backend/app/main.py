from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import logging
from typing import Any, AsyncIterator, Awaitable, Callable

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import Settings, load_settings
from .gemini_service import GeminiError, GeminiService
from .model_service import InvalidModelOutputError, ModelLoadError, ModelService
from .rate_limit import SlidingWindowRateLimiter
from .schemas import (
    BackendStatus,
    GeminiAnalysisResponse,
    GeminiCorrectionResponse,
    GeminiStatus,
    GeminiTextRequest,
    HealthResponse,
    PredictRequest,
    PredictionResponse,
    StatusResponse,
)

logger = logging.getLogger(__name__)


class RequestSizeLimitMiddleware:
    """Reject request bodies larger than the configured byte limit."""

    def __init__(self, app: Any, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def _reject(self, scope: Any, receive: Any, send: Any) -> None:
        response = JSONResponse(
            status_code=413,
            content={"detail": "Request body is too large."},
        )
        await response(scope, receive, send)

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[dict[str, Any]]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        if scope.get("type") != "http" or scope.get("method") not in {
            "POST",
            "PUT",
            "PATCH",
        }:
            await self.app(scope, receive, send)
            return

        headers = {key.lower(): value for key, value in scope.get("headers", [])}
        declared_length = headers.get(b"content-length")
        if declared_length is not None:
            try:
                length = int(declared_length)
            except ValueError:
                length = None
            if length is not None and length > self.max_bytes:
                await self._reject(scope, receive, send)
                return

        chunks: list[bytes] = []
        total = 0
        while True:
            message = await receive()
            message_type = message.get("type")
            if message_type == "http.disconnect":
                return
            if message_type != "http.request":
                continue
            chunk = message.get("body", b"")
            total += len(chunk)
            if total > self.max_bytes:
                await self._reject(scope, receive, send)
                return
            chunks.append(chunk)
            if not message.get("more_body", False):
                break

        full_body = b"".join(chunks)
        body_sent = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": full_body, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)


def _validation_detail(exc: RequestValidationError) -> str:
    messages: list[str] = []
    for error in exc.errors():
        error_type = error.get("type")
        location = error.get("loc", ())
        if error_type == "extra_forbidden":
            message = "Unexpected field in request."
        elif error_type == "missing" and location and location[-1] == "text":
            message = "Field 'text' is required."
        elif error_type == "json_invalid":
            message = "Invalid JSON request body."
        elif error_type == "value_error":
            context = error.get("ctx") or {}
            cause = context.get("error")
            message = str(cause) if cause is not None else "Invalid value."
        else:
            message = "Invalid request."
        if message not in messages:
            messages.append(message)
    return " ".join(messages) if messages else "Invalid request."


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    settings: Settings = application.state.settings
    application.state.model_service = None
    application.state.gemini_service = None
    try:
        service = ModelService.from_artifacts(settings.model_path, settings.labels_path)
    except ModelLoadError as exc:
        logger.error("Model could not be loaded at startup: %s", exc)
    except Exception:
        logger.exception("Unexpected error while loading the model at startup.")
    else:
        application.state.model_service = service
        logger.info("Emotion model loaded with %d labels.", len(service.labels))
    try:
        gemini_service = GeminiService(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            status_cache_seconds=settings.gemini_status_cache_seconds,
        )
    except Exception:
        logger.exception("Unexpected error while initializing Gemini service.")
    else:
        application.state.gemini_service = gemini_service
        logger.info(
            "Gemini service initialized (configured=%s, model=%s).",
            gemini_service.configured,
            settings.gemini_model,
        )
    try:
        yield
    finally:
        application.state.model_service = None
        application.state.gemini_service = None


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings if settings is not None else load_settings()
    application = FastAPI(
        title="MoodLens API",
        version="1.0.0",
        debug=False,
        lifespan=lifespan,
    )
    application.state.settings = resolved_settings
    application.state.model_service = None
    application.state.gemini_service = None
    gemini_rate_limiter = SlidingWindowRateLimiter(
        resolved_settings.gemini_rate_limit_per_minute
    )

    def enforce_gemini_rate_limit(request: Request) -> None:
        client = request.client
        key = client.host if client is not None else "unknown"
        allowed, retry_after = gemini_rate_limiter.allow(key)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many Gemini requests. Try again later.",
                headers={"Retry-After": str(retry_after)},
            )

    def gemini_service_for(request: Request) -> GeminiService | None:
        service = getattr(request.app.state, "gemini_service", None)
        return service if isinstance(service, GeminiService) else None

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"detail": _validation_detail(exc)},
        )

    @application.exception_handler(Exception)
    async def unexpected_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.error("Unhandled API error (%s).", type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error."},
        )

    @application.get(
        "/health",
        response_model=HealthResponse,
        responses={503: {"model": HealthResponse}},
    )
    def health(request: Request, response: Response) -> HealthResponse:
        service: ModelService | None = getattr(
            request.app.state, "model_service", None
        )
        if service is None:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            return HealthResponse(
                status="unhealthy",
                model_loaded=False,
                supported_emotions=[],
            )
        return HealthResponse(
            status="healthy",
            model_loaded=True,
            supported_emotions=list(service.labels),
        )

    @application.get("/status", response_model=StatusResponse)
    def service_status(request: Request) -> StatusResponse:
        now = datetime.now(timezone.utc)
        model_service = getattr(request.app.state, "model_service", None)
        model_loaded = model_service is not None
        backend = BackendStatus(
            status="green" if model_loaded else "yellow",
            reachable=True,
            model_loaded=model_loaded,
            last_checked_at=now,
            message=(
                "FastAPI is reachable and the ML model is loaded."
                if model_loaded
                else "FastAPI is reachable, but the ML model is not loaded."
            ),
        )
        gemini_service = gemini_service_for(request)
        if gemini_service is None:
            gemini = GeminiStatus(
                status="yellow",
                configured=False,
                connection_verified=False,
                connection_status="not_configured",
                model=resolved_settings.gemini_model,
                last_successful_check=None,
                last_checked_at=None,
                message="Gemini is not initialized on this server.",
            )
        else:
            gemini = gemini_service.get_status()
        return StatusResponse(backend=backend, gemini=gemini, checked_at=now)

    @application.post(
        "/gemini/correct", response_model=GeminiCorrectionResponse
    )
    def gemini_correct(
        payload: GeminiTextRequest, request: Request
    ) -> GeminiCorrectionResponse:
        enforce_gemini_rate_limit(request)
        service = gemini_service_for(request)
        if service is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Gemini is not configured.",
            )
        try:
            return service.correct(payload.text)
        except GeminiError as exc:
            logger.warning("Gemini correction failed (%s).", exc.code)
            raise HTTPException(
                status_code=exc.http_status,
                detail=exc.public_message,
            ) from None
        except Exception as exc:
            logger.error("Gemini correction failed (%s).", type(exc).__name__)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Gemini request failed.",
            ) from None

    @application.post(
        "/gemini/analyze", response_model=GeminiAnalysisResponse
    )
    def gemini_analyze(
        payload: GeminiTextRequest, request: Request
    ) -> GeminiAnalysisResponse:
        enforce_gemini_rate_limit(request)
        service = gemini_service_for(request)
        if service is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Gemini is not configured.",
            )
        try:
            return service.analyze(payload.text)
        except GeminiError as exc:
            logger.warning("Gemini analysis failed (%s).", exc.code)
            raise HTTPException(
                status_code=exc.http_status,
                detail=exc.public_message,
            ) from None
        except Exception as exc:
            logger.error("Gemini analysis failed (%s).", type(exc).__name__)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Gemini request failed.",
            ) from None

    @application.post("/predict", response_model=PredictionResponse)
    def predict(payload: PredictRequest, request: Request) -> PredictionResponse:
        service: ModelService | None = getattr(
            request.app.state, "model_service", None
        )
        if service is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model is unavailable.",
            )
        try:
            return service.predict(payload.text)
        except InvalidModelOutputError as exc:
            logger.error("The model returned invalid output: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Prediction failed.",
            ) from None
        except Exception as exc:
            logger.error("Prediction failed (%s).", type(exc).__name__)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Prediction failed.",
            ) from None

    application.add_middleware(
        RequestSizeLimitMiddleware, max_bytes=resolved_settings.max_request_body_bytes
    )
    if resolved_settings.cors_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=list(resolved_settings.cors_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "Accept"],
        )

    return application


app = create_app()
