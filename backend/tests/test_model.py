from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from app.config import LABELS_PATH, MODEL_PATH, SUPPORTED_EMOTIONS
from app.model_service import InvalidModelOutputError, ModelLoadError, ModelService

VALID_ROW = [0.05, 0.05, 0.70, 0.05, 0.10, 0.05]
VALID_PROBA = [VALID_ROW]
VALID_PREDICTION = ["joy"]


class StubModel:
    def __init__(
        self,
        proba: Any = None,
        prediction: Any = None,
        classes: Any = SUPPORTED_EMOTIONS,
    ) -> None:
        self._proba = np.asarray(VALID_PROBA if proba is None else proba)
        self._prediction = VALID_PREDICTION if prediction is None else prediction
        self.classes_ = np.asarray(classes, dtype=object)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self._proba

    def predict(self, texts: list[str]) -> Any:
        return self._prediction


@pytest.fixture(scope="module")
def real_service() -> ModelService:
    return ModelService.from_artifacts(MODEL_PATH, LABELS_PATH)


def test_loads_real_artifacts(real_service: ModelService) -> None:
    assert len(real_service.labels) == 6
    assert real_service.labels == SUPPORTED_EMOTIONS
    model_classes = tuple(
        str(item) for item in np.asarray(real_service.model.classes_).tolist()
    )
    assert model_classes == real_service.labels


def test_documented_example_with_real_model(real_service: ModelService) -> None:
    result = real_service.predict("I am feeling extremely happy today!")
    assert result.predicted_emotion == "joy"
    assert list(result.scores) == list(SUPPORTED_EMOTIONS)

    expected = {
        "anger": 0.006189,
        "fear": 0.007923,
        "joy": 0.886959,
        "love": 0.010848,
        "sadness": 0.086714,
        "surprise": 0.001367,
    }
    for label, value in expected.items():
        assert result.scores[label] == pytest.approx(value, abs=1e-6)

    values = list(result.scores.values())
    assert all(np.isfinite(value) and 0.0 <= value <= 1.0 for value in values)
    assert sum(values) == pytest.approx(1.0, abs=1e-5)
    assert max(result.scores, key=result.scores.__getitem__) == result.predicted_emotion


def test_valid_stub_model_contract_is_accepted() -> None:
    service = ModelService(model=StubModel(), labels=SUPPORTED_EMOTIONS)
    result = service.predict("I feel happy.")
    assert result.predicted_emotion == "joy"
    assert result.scores["joy"] == 0.7


@pytest.mark.parametrize(
    ("proba", "prediction"),
    [
        ([[0.5, 0.5]], ["joy"]),
        ([[float("nan"), 0.05, 0.70, 0.05, 0.10, 0.05]], ["joy"]),
        ([[0.0, 0.0, 1.1, -0.1, 0.0, 0.0]], ["joy"]),
        ([[0.1, 0.1, 0.1, 0.1, 0.1, 0.1]], ["joy"]),
        (VALID_PROBA, ["excited"]),
        (VALID_PROBA, ["anger"]),
        (VALID_PROBA, "joy"),
        (VALID_PROBA, []),
    ],
    ids=[
        "wrong-shape",
        "nan-score",
        "out-of-range",
        "wrong-sum",
        "unknown-label",
        "prediction-mismatch",
        "scalar-prediction",
        "empty-prediction",
    ],
)
def test_invalid_model_outputs_are_rejected(
    proba: Any, prediction: Any
) -> None:
    service = ModelService(
        model=StubModel(proba=proba, prediction=prediction),
        labels=SUPPORTED_EMOTIONS,
    )
    with pytest.raises(InvalidModelOutputError):
        service.predict("I feel happy.")


def test_missing_artifact_raises_model_load_error() -> None:
    missing_model = MODEL_PATH.parent / "missing_model.pkl"
    with pytest.raises(ModelLoadError):
        ModelService.from_artifacts(missing_model, LABELS_PATH)


def test_label_order_mismatch_is_rejected() -> None:
    reversed_labels = tuple(reversed(SUPPORTED_EMOTIONS))
    with pytest.raises(ModelLoadError):
        ModelService(
            model=StubModel(classes=reversed_labels),
            labels=reversed_labels,
        )


def test_model_classes_mismatch_is_rejected() -> None:
    with pytest.raises(ModelLoadError):
        ModelService(
            model=StubModel(classes=tuple(reversed(SUPPORTED_EMOTIONS))),
            labels=SUPPORTED_EMOTIONS,
        )
