import csv
import json
import subprocess
import sys

import pytest


def test_training_command_produces_reports(tmp_path, transactions):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    transactions.to_csv(data_dir / "creditcard.csv", index=False)
    output = tmp_path / "artifacts"

    result = subprocess.run(
        [sys.executable, "-m", "fraud_detector.train", "--data", "data/creditcard.csv",
         "--output", "artifacts"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert "Loaded 960 transactions with 18 frauds" in result.stdout
    assert "False alarms" in result.stdout
    assert {file.name for file in output.iterdir()} == {
        "metrics.json", "split_summary.csv", "class_distribution.png", "test_precision_recall.png"
    }
    with (output / "split_summary.csv").open(newline="", encoding="utf-8") as file:
        summaries = list(csv.DictReader(file))
    assert [row["split"] for row in summaries] == ["train", "validation", "test"]
    assert [int(row["frauds"]) for row in summaries] == [11, 4, 3]
    for filename in ("class_distribution.png", "test_precision_recall.png"):
        assert (output / filename).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["dataset"]["frauds"] == 18
    assert metrics["kaggle_reference"]["expected_frauds"] == 492
    assert metrics["splits"]["test"]["fraud_rate"] == pytest.approx(3 / 190)
    assert "Time" not in metrics["features"]
    assert metrics["dummy"]["test"]["accuracy"] == pytest.approx(187 / 190)
    assert metrics["dummy"]["test"]["recall"] == metrics["dummy"]["test"]["caught_fraud"] == 0

    models = metrics["models"]
    assert set(models) == {"Logistic Regression", "Random Forest", "SMOTE + Logistic Regression"}
    preferred = models[metrics["preferred_model"]]["validation"]
    assert preferred["f2"] == max(result["validation"]["f2"] for result in models.values())
    for result in models.values():
        test = result["test"]
        assert 0 <= test["average_precision"] <= 1
        assert test["default_threshold"]["threshold"] == 0.5
        assert test["selected_threshold"]["threshold"] == result["validation"]["threshold"]
        for name in ("default_threshold", "selected_threshold"):
            row = test[name]
            (tn, fp), (fn, tp) = row["confusion_matrix"]
            assert tn + fp == 187
            assert fn + tp == 3
            assert (row["caught_fraud"], row["missed_fraud"], row["false_alarms"]) == (tp, fn, fp)
