from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
from typing import Mapping
from urllib.parse import urlsplit

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = BACKEND_DIR / "emotion_model"
MODEL_PATH = MODEL_DIR / "emotion_model.pkl"
LABELS_PATH = MODEL_DIR / "emotion_labels.pkl"
BACKEND_ENV_PATH = BACKEND_DIR / ".env"

SUPPORTED_EMOTIONS = ("anger", "fear", "joy", "love", "sadness", "surprise")
DEFAULT_MAX_REQUEST_BODY_BYTES = 8192
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_STATUS_CACHE_SECONDS = 60
DEFAULT_GEMINI_RATE_LIMIT_PER_MINUTE = 10
_ENV_KEY_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_MODEL_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")


class ConfigurationError(ValueError):
    """Raised when backend environment configuration is invalid."""


@dataclass(frozen=True)
class Settings:
    model_path: Path = MODEL_PATH
    labels_path: Path = LABELS_PATH
    cors_origins: tuple[str, ...] = ()
    max_request_body_bytes: int = DEFAULT_MAX_REQUEST_BODY_BYTES
    gemini_api_key: str | None = field(default=None, repr=False)
    gemini_model: str = DEFAULT_GEMINI_MODEL
    gemini_status_cache_seconds: int = DEFAULT_GEMINI_STATUS_CACHE_SECONDS
    gemini_rate_limit_per_minute: int = DEFAULT_GEMINI_RATE_LIMIT_PER_MINUTE


def _parse_origin(raw: str) -> str:
    if "*" in raw:
        raise ConfigurationError("CORS origins must not contain wildcards.")
    try:
        parsed = urlsplit(raw)
    except ValueError as exc:
        raise ConfigurationError("Invalid CORS origin.") from exc
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ConfigurationError(
            "Invalid CORS origin. Use an exact http:// or https:// origin without a path."
        )
    return f"{parsed.scheme}://{parsed.netloc}"


def _parse_cors_origins(raw: str | None) -> tuple[str, ...]:
    if raw is None or not raw.strip():
        return ()
    origins: list[str] = []
    for item in raw.split(","):
        value = item.strip()
        if not value:
            continue
        origin = _parse_origin(value)
        if origin not in origins:
            origins.append(origin)
    return tuple(origins)


def _parse_max_body_bytes(raw: str | None) -> int:
    if raw is None or not raw.strip():
        return DEFAULT_MAX_REQUEST_BODY_BYTES
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(
            "MAX_REQUEST_BODY_BYTES must be a positive integer."
        ) from exc
    if value <= 0:
        raise ConfigurationError("MAX_REQUEST_BODY_BYTES must be a positive integer.")
    return value


def _load_dotenv(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        raise ConfigurationError("Could not read backend/.env.") from exc

    values: dict[str, str] = {}
    for line_number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[7:].lstrip()
        if "=" not in stripped:
            raise ConfigurationError(
                f"Invalid line {line_number} in backend/.env."
            )
        key, value = stripped.split("=", 1)
        key = key.strip()
        if not _ENV_KEY_PATTERN.fullmatch(key):
            raise ConfigurationError(
                f"Invalid line {line_number} in backend/.env."
            )
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        values[key] = value
    return values


def _parse_gemini_api_key(raw: str | None) -> str | None:
    if raw is None:
        return None
    value = raw.strip()
    if not value:
        return None
    if len(value) > 4096:
        raise ConfigurationError("GEMINI_API_KEY is invalid.")
    return value


def _parse_gemini_model(raw: str | None) -> str:
    if raw is None or not raw.strip():
        return DEFAULT_GEMINI_MODEL
    value = raw.strip()
    if not _MODEL_NAME_PATTERN.fullmatch(value):
        raise ConfigurationError("GEMINI_MODEL must be a valid model name.")
    return value


def load_settings(
    environ: Mapping[str, str] | None = None,
    dotenv_path: Path = BACKEND_ENV_PATH,
) -> Settings:
    if environ is None:
        env: Mapping[str, str] = dict(_load_dotenv(dotenv_path))
        env.update(os.environ)
    else:
        env = environ
    return Settings(
        cors_origins=_parse_cors_origins(env.get("CORS_ORIGINS")),
        max_request_body_bytes=_parse_max_body_bytes(
            env.get("MAX_REQUEST_BODY_BYTES")
        ),
        gemini_api_key=_parse_gemini_api_key(env.get("GEMINI_API_KEY")),
        gemini_model=_parse_gemini_model(env.get("GEMINI_MODEL")),
    )
