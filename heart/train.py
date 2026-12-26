"""Train, select, evaluate and save the model.

Run with: python -m heart.train

Protocol
1. Hold out 20% of patients. They are not looked at until the final step.
2. Compare candidates with patient-grouped 5-fold cross-validation on the rest.
3. Prefer the simplest model unless another is better by more than one standard error.
4. Pick the decision threshold from out-of-fold probabilities (never from the test set).
5. Refit on all training patients and report once on the held-out patients.

This runs once per feature set in config.VARIANTS (with and without blood pressure).
"""

import json
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from catboost import CatBoostClassifier
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from . import config
from .features import add_history
from .model import contributions


def candidates(features: list[str]) -> dict:
    """Listed from simplest to most complex."""
    estimators = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=10, random_state=config.SEED, n_jobs=-1,
            monotonic_cst=config.monotone(features),
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, random_state=config.SEED,
            monotone_constraints=tuple(config.monotone(features)),
        ),
        "CatBoost": CatBoostClassifier(
            iterations=300, depth=4, learning_rate=0.05, random_seed=config.SEED,
            verbose=0, allow_writing_files=False, monotone_constraints=config.monotone(features),
        ),
    }
    return {
        name: Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", estimator),
        ])
        for name, estimator in estimators.items()
    }


def cross_validate(pipeline, X, y, groups):
    out_of_fold = np.zeros(len(y))
    scores = []
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=config.SEED)
    for fit_rows, check_rows in folds.split(X, y, groups):
        pipeline.fit(X.iloc[fit_rows], y.iloc[fit_rows])
        out_of_fold[check_rows] = pipeline.predict_proba(X.iloc[check_rows])[:, 1]
        scores.append(average_precision_score(y.iloc[check_rows], out_of_fold[check_rows]))
    return out_of_fold, np.array(scores)


def threshold_for_recall(y, probability, recall: float) -> float:
    """Highest threshold that still catches the requested share of positives."""
    positives = np.sort(probability[np.asarray(y) == 1])
    return float(positives[int(np.floor((1 - recall) * len(positives)))])


def evaluate(y, probability, threshold: float) -> dict:
    flagged = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y, flagged, labels=[0, 1]).ravel()
    return {
        "average_precision": float(average_precision_score(y, probability)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "brier": float(brier_score_loss(y, probability)),
        "recall": float(tp / (tp + fn)),
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "f1": float(2 * tp / (2 * tp + fp + fn)),
        "accuracy": float((tp + tn) / (tp + tn + fp + fn)),
        "specificity": float(tn / (tn + fp)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def patient_bootstrap(y, probability, threshold, groups, rounds: int = 500) -> dict:
    """95% intervals, resampling whole patients because their readings are correlated."""
    rng = np.random.default_rng(config.SEED)
    rows = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    keys = ["average_precision", "roc_auc", "recall", "precision", "f1", "accuracy"]
    samples = {key: [] for key in keys}
    for _ in range(rounds):
        index = np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])
        result = evaluate(y[index], probability[index], threshold)
        for key in keys:
            samples[key].append(result[key])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in samples.items()}


def thin(*arrays, points: int = 120):
    index = np.unique(np.linspace(0, len(arrays[0]) - 1, points).astype(int))
    return [np.round(a[index], 4).tolist() for a in arrays]


def train_variant(features, X, y, groups, train_rows, test_rows, rounds, names):
    """Select, fit and evaluate one model on the given features."""
    X_train, y_train = X[features].iloc[train_rows], y.iloc[train_rows]
    g_train = groups.iloc[train_rows]
    X_test, y_test = X[features].iloc[test_rows], y.iloc[test_rows].to_numpy()

    models = {n: m for n, m in candidates(features).items() if names is None or n in names}
    results, out_of_fold = {}, {}
    for name, pipeline in models.items():
        out_of_fold[name], scores = cross_validate(pipeline, X_train, y_train, g_train)
        results[name] = {
            "cv_average_precision": float(scores.mean()),
            "cv_standard_error": float(scores.std(ddof=1) / np.sqrt(len(scores))),
            "cv_roc_auc": float(roc_auc_score(y_train, out_of_fold[name])),
        }
        error = results[name]["cv_standard_error"]
        print(f"  {name:20} CV average precision {scores.mean():.4f} (standard error {error:.4f})")

    best = max(results, key=lambda n: results[n]["cv_average_precision"])
    floor = results[best]["cv_average_precision"] - results[best]["cv_standard_error"]
    chosen = next(n for n in models if results[n]["cv_average_precision"] >= floor)
    threshold = threshold_for_recall(y_train, out_of_fold[chosen], config.TARGET_RECALL)

    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        probability = pipeline.predict_proba(X_test)[:, 1]
        cut = threshold_for_recall(y_train, out_of_fold[name], config.TARGET_RECALL)
        results[name]["test"] = evaluate(y_test, probability, cut)

    model = models[chosen]
    probability = model.predict_proba(X_test)[:, 1]
    precision, recall, _ = precision_recall_curve(y_test, probability)
    fpr, tpr, _ = roc_curve(y_test, probability)
    observed, predicted = calibration_curve(y_test, probability, n_bins=8)
    pr_recall, pr_precision = thin(recall, precision)
    roc_fpr, roc_tpr = thin(fpr, tpr)

    # How much each result depends on an input that a device or user may not supply.
    without = {}
    for label, source in [("age", "age"), ("SpO2", "spo2_percent"), ("activity level", "activity_level")]:
        hidden = X_test.copy()
        hidden[[n for n in features if n.removesuffix("_avg") == source]] = np.nan
        scored = evaluate(y_test, model.predict_proba(hidden)[:, 1], threshold)
        without[label] = {k: scored[k] for k in ("recall", "precision")}

    # Mean absolute contribution of each feature, for the global importance chart.
    background = model[:-1].transform(X_train.sample(min(len(X_train), 500), random_state=config.SEED))
    importance = np.abs(contributions(model[-1], background)).mean(axis=0)

    return model, {
        "model": chosen,
        "features": features,
        "threshold": threshold,
        "candidates": results,
        "test": evaluate(y_test, probability, threshold),
        "test_without": without,
        "test_ci95": patient_bootstrap(
            y_test, probability, threshold, groups.iloc[test_rows].to_numpy(), rounds
        ),
        "curves": {
            "pr": {"recall": pr_recall, "precision": pr_precision},
            "roc": {"fpr": roc_fpr, "tpr": roc_tpr},
            "calibration": {"predicted": predicted.tolist(), "observed": observed.tolist()},
        },
        "importance": dict(zip(features, importance.round(4).tolist(), strict=True)),
    }


def train(data: pd.DataFrame, rounds: int = 500, names: list[str] | None = None):
    data = add_history(data)
    X, y, groups = data[config.FEATURES].astype(float), data["label"], data["patient_id"]
    split = GroupShuffleSplit(1, test_size=0.2, random_state=config.SEED)
    train_rows, test_rows = next(split.split(X, y, groups))

    models, variants = {}, {}
    for variant, features in config.VARIANTS.items():
        print(f"{variant} model ({len(features)} inputs)")
        models[variant], variants[variant] = train_variant(
            features, X, y, groups, train_rows, test_rows, rounds, names
        )

    # A simple vital-sign rule, to show what the models add over thresholds.
    rule = (
        (data.systolic_bp_mmhg_avg >= 150) | (data.heart_rate_bpm_avg >= 100)
    ).to_numpy()[test_rows].astype(float)

    # Age is the strongest single input, so show what it achieves on its own.
    age = LogisticRegression().fit(X[["age"]].iloc[train_rows], y.iloc[train_rows])
    age_only = age.predict_proba(X[["age"]].iloc[test_rows])[:, 1]

    metadata = {
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "target_recall": config.TARGET_RECALL,
        "data": {
            "train_readings": len(train_rows), "test_readings": len(test_rows),
            "train_patients": int(groups.iloc[train_rows].nunique()),
            "test_patients": int(groups.iloc[test_rows].nunique()),
            "positive_rate": float(y.mean()),
        },
        "rule_baseline": evaluate(y.iloc[test_rows].to_numpy(), rule, 0.5),
        "age_only_baseline": evaluate(y.iloc[test_rows].to_numpy(), age_only, 0.5),
        "variants": variants,
    }
    return models, metadata


def main() -> None:
    models, metadata = train(pd.read_csv(config.DATASET))
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, config.MODEL_FILE, compress=3)
    config.METADATA_FILE.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    for name, card in metadata["variants"].items():
        test = card["test"]
        print(f"\n{name}: {card['model']}, threshold {card['threshold']:.3f}")
        print("  held-out patients: " + ", ".join(
            f"{k} {test[k]:.3f}"
            for k in ("average_precision", "roc_auc", "recall", "precision", "f1", "accuracy", "brier")
        ))


if __name__ == "__main__":
    main()
