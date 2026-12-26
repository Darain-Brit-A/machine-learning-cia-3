"""Load the saved pipeline, score readings and explain the score."""

import json
import logging

import joblib
import numpy as np
import sklearn

from . import config
from .features import build_row

log = logging.getLogger(__name__)


def contributions(estimator, scaled: np.ndarray) -> np.ndarray:
    """SHAP values of the positive class, one row per input row.

    Linear models have an exact closed form on standardised inputs (coefficient x value,
    in log-odds). Tree models use shap's TreeExplainer.
    """
    if hasattr(estimator, "coef_"):
        return scaled * estimator.coef_[0]
    import shap

    values = shap.TreeExplainer(estimator).shap_values(scaled)
    if isinstance(values, list):
        return values[1]
    return values[..., 1] if values.ndim == 3 else values


class RiskModel:
    def __init__(self, model_file=config.MODEL_FILE, metadata_file=config.METADATA_FILE):
        self.metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        if self.metadata["features"] != config.FEATURES:
            raise RuntimeError("Saved model uses different features. Run: python -m heart.train")
        if self.metadata["sklearn_version"] != sklearn.__version__:
            log.warning(
                "Model saved with scikit-learn %s, running %s. Retrain: python -m heart.train",
                self.metadata["sklearn_version"], sklearn.__version__,
            )
        self.pipeline = joblib.load(model_file)
        self.threshold = float(self.metadata["threshold"])

    def level(self, probability: float) -> str:
        if probability < self.threshold:
            return "low"
        return "high" if probability >= config.HIGH_RISK else "elevated"

    def score(self, reading: dict, earlier: list[dict]) -> dict:
        row = build_row(reading, earlier)
        probability = float(self.pipeline.predict_proba(row)[0, 1])
        scaled = self.pipeline[:-1].transform(row)
        values = contributions(self.pipeline[-1], scaled)[0]
        explanation = sorted(
            (
                {
                    "feature": name,
                    "label": config.LABELS[name],
                    "value": None if np.isnan(row[name].iloc[0]) else round(float(row[name].iloc[0]), 2),
                    "contribution": round(float(value), 4),
                }
                for name, value in zip(config.FEATURES, values)
            ),
            key=lambda item: abs(item["contribution"]),
            reverse=True,
        )
        return {
            "prediction": int(probability >= self.threshold),
            "risk_score": probability,
            "risk_level": self.level(probability),
            "threshold": self.threshold,
            "explanation": explanation,
            "imputed_features": [n for n in config.DEMOGRAPHICS + config.VITALS if reading.get(n) is None],
            "history_length": min(len(earlier) + 1, config.HISTORY_WINDOW),
        }
