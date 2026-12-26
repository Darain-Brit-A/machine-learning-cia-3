"""Load the saved pipeline, score readings and explain the score."""

import json
import logging

import joblib
import numpy as np
import sklearn

from . import config
from .features import build_row

log = logging.getLogger(__name__)


def tree_explainer(estimator):
    import shap

    return shap.TreeExplainer(estimator)


def contributions(estimator, scaled: np.ndarray, explainer=None) -> np.ndarray:
    """SHAP values of the positive class, one row per input row.

    Linear models have an exact closed form on standardised inputs (coefficient x value,
    in log-odds). Tree models use shap's TreeExplainer.
    """
    if hasattr(estimator, "coef_"):
        return scaled * estimator.coef_[0]
    values = (explainer or tree_explainer(estimator)).shap_values(scaled)
    if isinstance(values, list):
        return values[1]
    return values[..., 1] if values.ndim == 3 else values


class RiskModel:
    """The two fitted pipelines. Readings without blood pressure use the "wearable" one."""

    def __init__(self, model_file=config.MODEL_FILE, metadata_file=config.METADATA_FILE):
        self.metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        saved = {name: v["features"] for name, v in self.metadata.get("variants", {}).items()}
        if saved != config.VARIANTS:
            raise RuntimeError("Saved model uses different features. Run: python -m heart.train")
        if self.metadata["sklearn_version"] != sklearn.__version__:
            log.warning(
                "Model saved with scikit-learn %s, running %s. Retrain: python -m heart.train",
                self.metadata["sklearn_version"], sklearn.__version__,
            )
        self.pipelines = joblib.load(model_file)
        # Built once: constructing them dominates the cost of a prediction.
        self.explainers = {
            name: None if hasattr(p[-1], "coef_") else tree_explainer(p[-1])
            for name, p in self.pipelines.items()
        }

    @property
    def description(self) -> str:
        return ", ".join(f"{v['model']} ({name})" for name, v in self.metadata["variants"].items())

    @staticmethod
    def level(probability: float, threshold: float) -> str:
        if probability < threshold:
            return "low"
        return "high" if probability >= max(config.HIGH_RISK, threshold) else "elevated"

    def score(self, reading: dict, earlier: list[dict]) -> dict:
        has_pressure = all(reading.get(n) is not None for n in config.BLOOD_PRESSURE)
        variant = "full" if has_pressure else "wearable"
        features = config.VARIANTS[variant]
        pipeline = self.pipelines[variant]
        threshold = float(self.metadata["variants"][variant]["threshold"])

        row = build_row(reading, earlier, features)
        probability = float(pipeline.predict_proba(row)[0, 1])
        scaled = pipeline[:-1].transform(row)
        values = contributions(pipeline[-1], scaled, self.explainers[variant])[0]
        explanation = sorted(
            (
                {
                    "feature": name,
                    "label": config.LABELS[name],
                    "value": None if np.isnan(row[name].iloc[0]) else round(float(row[name].iloc[0]), 2),
                    "contribution": round(float(value), 4),
                }
                for name, value in zip(features, values, strict=True)
            ),
            key=lambda item: abs(item["contribution"]),
            reverse=True,
        )
        return {
            "prediction": int(probability >= threshold),
            "risk_score": probability,
            "risk_level": self.level(probability, threshold),
            "threshold": threshold,
            "model_variant": variant,
            "explanation": explanation,
            "imputed_features": [
                n for n in config.DEMOGRAPHICS + config.VITALS
                if n in features and reading.get(n) is None
            ],
            "history_length": len(earlier) + 1,
        }
