from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .config import SUPPORTED_EMOTIONS
from .schemas import PredictionResponse

SUM_TOLERANCE = 1e-4
STARTUP_PROBE_TEXT = "I feel happy today."


class ModelLoadError(RuntimeError):
    """Raised when model artifacts cannot be loaded or validated."""


class InvalidModelOutputError(RuntimeError):
    """Raised when the model returns an invalid prediction."""


def _load_labels(path: Path) -> tuple[str, ...]:
    if not path.is_file():
        raise ModelLoadError(f"Label artifact not found: {path}")
    try:
        raw_labels = joblib.load(path)
        label_array = np.asarray(raw_labels)
    except Exception as exc:
        raise ModelLoadError(f"Could not load label artifact {path}: {exc}") from exc

    if label_array.ndim != 1 or label_array.size != len(SUPPORTED_EMOTIONS):
        raise ModelLoadError("Label artifact must contain exactly six labels.")

    values = label_array.tolist()
    if not all(isinstance(value, str) for value in values):
        raise ModelLoadError("Label artifact must contain only strings.")

    labels = tuple(values)
    if len(set(labels)) != len(labels):
        raise ModelLoadError("Label artifact contains duplicate labels.")
    if labels != SUPPORTED_EMOTIONS:
        raise ModelLoadError(
            "Label artifact does not match the supported emotion order."
        )
    return labels


def _load_model(path: Path) -> Any:
    if not path.is_file():
        raise ModelLoadError(f"Model artifact not found: {path}")
    try:
        return joblib.load(path)
    except Exception as exc:
        raise ModelLoadError(f"Could not load model artifact {path}: {exc}") from exc


@dataclass
class ModelService:
    model: Any
    labels: tuple[str, ...]

    def __post_init__(self) -> None:
        self._validate_contract()

    def _validate_contract(self) -> None:
        if self.labels != SUPPORTED_EMOTIONS:
            raise ModelLoadError(
                "Label artifact does not match the supported emotion order."
            )
        for method_name in ("predict", "predict_proba"):
            if not callable(getattr(self.model, method_name, None)):
                raise ModelLoadError(f"Model does not provide {method_name}().")

        raw_classes = getattr(self.model, "classes_", None)
        if raw_classes is None:
            raise ModelLoadError("Model classes are unavailable.")
        try:
            class_array = np.asarray(raw_classes)
        except Exception as exc:
            raise ModelLoadError("Model classes could not be read.") from exc
        if class_array.ndim != 1:
            raise ModelLoadError("Model classes must be a one-dimensional list.")

        model_classes = tuple(str(item) for item in class_array.tolist())
        if model_classes != self.labels:
            raise ModelLoadError("Model classes do not match the label artifact.")

    @classmethod
    def from_artifacts(cls, model_path: Path, labels_path: Path) -> "ModelService":
        labels = _load_labels(Path(labels_path))
        model = _load_model(Path(model_path))
        service = cls(model=model, labels=labels)
        try:
            service.predict(STARTUP_PROBE_TEXT)
        except InvalidModelOutputError as exc:
            raise ModelLoadError(f"Model validation failed: {exc}") from exc
        return service

    def _run_model(self, text: str) -> tuple[str, np.ndarray]:
        try:
            proba_raw = self.model.predict_proba([text])
        except Exception as exc:
            raise InvalidModelOutputError("predict_proba failed.") from exc

        try:
            proba = np.asarray(proba_raw, dtype=float)
        except (TypeError, ValueError) as exc:
            raise InvalidModelOutputError(
                "predict_proba returned non-numeric data."
            ) from exc

        if proba.shape != (1, len(self.labels)):
            raise InvalidModelOutputError(
                "predict_proba returned an unexpected shape."
            )

        row = proba[0]
        if not np.all(np.isfinite(row)):
            raise InvalidModelOutputError("Scores contain non-finite values.")
        if np.any(row < 0.0) or np.any(row > 1.0):
            raise InvalidModelOutputError("Scores are outside the 0..1 range.")
        if abs(float(np.sum(row)) - 1.0) > SUM_TOLERANCE:
            raise InvalidModelOutputError("Scores do not sum to approximately 1.")

        try:
            prediction_raw = self.model.predict([text])
        except Exception as exc:
            raise InvalidModelOutputError("predict failed.") from exc

        try:
            prediction_array = np.asarray(prediction_raw, dtype=object)
        except Exception as exc:
            raise InvalidModelOutputError("predict returned unreadable data.") from exc
        if prediction_array.shape != (1,):
            raise InvalidModelOutputError("predict returned an unexpected shape.")

        prediction_value = prediction_array[0]
        if not isinstance(prediction_value, str):
            raise InvalidModelOutputError("predict did not return a string label.")
        predicted_label = str(prediction_value)
        if predicted_label not in self.labels:
            raise InvalidModelOutputError("predict returned an unsupported label.")

        return predicted_label, row

    def predict(self, text: str) -> PredictionResponse:
        predicted_label, row = self._run_model(text)
        highest_label = self.labels[int(np.argmax(row))]
        if predicted_label != highest_label:
            raise InvalidModelOutputError(
                "Prediction does not match the highest probability."
            )

        scores = {
            label: round(float(row[index]), 6)
            for index, label in enumerate(self.labels)
        }
        return PredictionResponse(predicted_emotion=predicted_label, scores=scores)
