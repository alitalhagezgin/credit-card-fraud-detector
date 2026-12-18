"""Fit classifiers, freeze validation choices, and evaluate on held-out data."""

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ResamplingPipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraud_detector.data import FEATURE_COLUMNS, LABEL_COLUMN, DataError

SEED = 42
DEFAULT_THRESHOLD = 0.5


def select_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Maximize validation F2, then precision, then the threshold itself."""
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    # A cutoff includes every row tied at that score.
    score_ends = np.flatnonzero(np.r_[sorted_scores[:-1] != sorted_scores[1:], True])
    thresholds = sorted_scores[score_ends]
    true_positives = np.cumsum(labels[order])[score_ends]
    alerts = score_ends + 1
    false_positives = alerts - true_positives
    false_negatives = labels.sum() - true_positives
    precision = true_positives / alerts
    f2 = 5 * true_positives / (5 * true_positives + 4 * false_negatives + false_positives)
    best = np.lexsort((thresholds, precision, f2))[-1]
    return float(thresholds[best])


def classification_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel().tolist()
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn),
        "f2": 5 * tp / (5 * tp + 4 * fn + fp),
        "caught_fraud": tp,
        "missed_fraud": fn,
        "false_alarms": fp,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def evaluate_threshold(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    return {"threshold": threshold, **classification_metrics(labels, scores >= threshold)}


def run_experiment(splits: dict[str, pd.DataFrame]) -> tuple[dict, dict[str, np.ndarray]]:
    train = splits["train"]
    train_features = train[FEATURE_COLUMNS]
    train_labels = train[LABEL_COLUMN]
    smallest_class = int(train_labels.value_counts().min())
    if smallest_class < 2:
        raise DataError("SMOTE needs at least two training examples in each class.")
    neighbors = min(5, smallest_class - 1)
    logistic_settings = {"max_iter": 1_000, "random_state": SEED}

    dummy = DummyClassifier(strategy="constant", constant=0)
    dummy.fit(train_features, train_labels)
    forest = RandomForestClassifier(
        n_estimators=100, max_depth=12, min_samples_leaf=2, random_state=SEED, n_jobs=-1
    )
    learners = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(**logistic_settings)
        ),
        "Random Forest": forest,
        "SMOTE + Logistic Regression": ResamplingPipeline(
            [
                ("scale", StandardScaler()),
                ("smote", SMOTE(random_state=SEED, k_neighbors=neighbors)),
                ("model", LogisticRegression(**logistic_settings)),
            ]
        ),
    }
    for learner in learners.values():
        learner.fit(train_features, train_labels)
    # Preserve a fixed summation order when combining tree probabilities.
    forest.set_params(n_jobs=1)

    validation = splits["validation"]
    validation_features = validation[FEATURE_COLUMNS]
    validation_labels = validation[LABEL_COLUMN].to_numpy()
    validation_results = {}
    for name, learner in learners.items():
        scores = learner.predict_proba(validation_features)[:, 1]
        threshold = select_threshold(validation_labels, scores)
        validation_results[name] = {
            **evaluate_threshold(validation_labels, scores, threshold),
            "average_precision": float(average_precision_score(validation_labels, scores)),
        }

    preferred_model = max(
        validation_results,
        key=lambda name: tuple(
            validation_results[name][metric] for metric in ("f2", "precision", "average_precision")
        ),
    )

    # All validation decisions are fixed before test predictions are made.
    test = splits["test"]
    test_features = test[FEATURE_COLUMNS]
    test_labels = test[LABEL_COLUMN].to_numpy()
    dummy_predictions = dummy.predict(test_features)
    dummy_result = {
        "accuracy": float(accuracy_score(test_labels, dummy_predictions)),
        **classification_metrics(test_labels, dummy_predictions),
    }
    results = {}
    test_scores = {}
    for name, learner in learners.items():
        scores = learner.predict_proba(test_features)[:, 1]
        test_scores[name] = scores
        selected = validation_results[name]
        results[name] = {
            "validation": selected,
            "test": {
                "average_precision": float(average_precision_score(test_labels, scores)),
                "default_threshold": evaluate_threshold(test_labels, scores, DEFAULT_THRESHOLD),
                "selected_threshold": evaluate_threshold(test_labels, scores, selected["threshold"]),
            },
        }

    return {
        "seed": SEED,
        "features": FEATURE_COLUMNS,
        "smote_k_neighbors": neighbors,
        "preferred_model": preferred_model,
        "dummy": {"name": "DummyClassifier", "test": dummy_result},
        "models": results,
    }, test_scores
