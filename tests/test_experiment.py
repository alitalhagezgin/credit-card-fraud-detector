import numpy as np

from fraud_detector.data import chronological_split
from fraud_detector.experiment import evaluate_threshold, run_experiment, select_threshold


def test_f2_threshold_can_prefer_recall_over_precision():
    labels = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.7, 0.8, 0.7])

    threshold = select_threshold(labels, scores)
    metrics = evaluate_threshold(labels, scores, threshold)

    assert threshold == 0.7
    assert metrics["recall"] == 1
    assert metrics["precision"] == 0.5
    assert metrics["confusion_matrix"] == [[0, 2], [0, 2]]


def test_threshold_breaks_f2_tie_by_precision_and_uses_upper_score():
    labels = np.array([1, 1, *([0] * 8)])
    scores = np.array([0.9, *([0.2] * 9)])
    high = evaluate_threshold(labels, scores, 0.9)
    low = evaluate_threshold(labels, scores, 0.2)

    assert high["f2"] == low["f2"]
    assert high["precision"] > low["precision"]
    assert select_threshold(labels, scores) == 0.9


def test_changing_test_data_leaves_validation_choices_fixed(transactions):
    splits = chronological_split(transactions)
    original, _ = run_experiment(splits)

    changed_test = splits["test"].copy()
    changed_test["Class"] = 1 - changed_test["Class"]
    changed_test["V1"] *= 100
    changed, _ = run_experiment({**splits, "test": changed_test})

    assert original["preferred_model"] == changed["preferred_model"]
    for name, result in original["models"].items():
        assert result["validation"] == changed["models"][name]["validation"]
