"""Render the experiment as CSV, JSON, plots, and a console summary."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter
from sklearn.metrics import precision_recall_curve


def plot_class_distribution(splits: dict, destination: Path) -> None:
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    positions = np.arange(len(splits))
    positives = [split["frauds"] for split in splits.values()]
    negatives = [split["transactions"] - split["frauds"] for split in splits.values()]
    axis.set_yscale("log")
    normal_bars = axis.bar(positions - 0.19, negatives, 0.36, label="Normal", color="#285880")
    fraud_bars = axis.bar(positions + 0.19, positives, 0.36, label="Fraud", color="#c15925")
    axis.bar_label(normal_bars, fmt="{:,.0f}", padding=4)
    axis.bar_label(fraud_bars, fmt="{:,.0f}", padding=4)
    axis.set_ylim(0.7, max(negatives + positives) * 3)
    axis.set_xticks(positions, [name.title() for name in splits])
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axis.set(title="Transaction counts by split", ylabel="Transactions (log scale)")
    axis.grid(axis="y", alpha=0.2)
    axis.set_axisbelow(True)
    axis.legend()
    figure.savefig(destination, dpi=150)


def plot_test_precision_recall(
    metrics: dict, test_labels: np.ndarray, test_scores: dict[str, np.ndarray], destination: Path
) -> None:
    figure = Figure(figsize=(8, 5), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.set_prop_cycle(color=["#285880", "#27765a", "#c15925"])
    for name, scores in test_scores.items():
        precision, recall, _ = precision_recall_curve(test_labels, scores)
        result = metrics["models"][name]["test"]
        average_precision = result["average_precision"]
        (curve,) = axis.step(
            recall, precision, where="post", label=f"{name} (AP {average_precision:.3f})"
        )
        selected = result["selected_threshold"]
        axis.scatter(
            selected["recall"], selected["precision"], color=curve.get_color(), edgecolors="white",
            linewidths=0.7, s=55, zorder=3, clip_on=False,
        )

    prevalence = metrics["splits"]["test"]["fraud_rate"]
    axis.axhline(
        prevalence, color="#555555", linestyle="--", label=f"Test fraud rate ({prevalence:.3%})"
    )
    axis.set(
        title="Test precision–recall\nDots show validation-selected thresholds",
        xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(-0.025, 1.04),
    )
    axis.grid(alpha=0.2)
    axis.legend(loc="best")
    figure.savefig(destination, dpi=150)


def write_artifacts(
    output: Path, metrics: dict, test_labels: np.ndarray, test_scores: dict[str, np.ndarray]
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".report-", dir=output) as directory:
        staging = Path(directory)
        summary = pd.DataFrame.from_dict(metrics["splits"], orient="index").rename_axis("split")
        summary.to_csv(staging / "split_summary.csv")
        plot_class_distribution(metrics["splits"], staging / "class_distribution.png")
        plot_test_precision_recall(
            metrics, test_labels, test_scores, staging / "test_precision_recall.png"
        )
        (staging / "metrics.json").write_text(
            json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        for filename in (
            "split_summary.csv", "class_distribution.png", "test_precision_recall.png", "metrics.json"
        ):
            (staging / filename).replace(output / filename)


def print_summary(metrics: dict, output: Path) -> None:
    measured = metrics["dataset"]
    print(
        f"Loaded {measured['transactions']:,} transactions with {measured['frauds']:,} frauds "
        f"({measured['fraud_rate']:.3%})."
    )
    for name, split in metrics["splits"].items():
        print(
            f"  {name.title():<11} {split['transactions']:>8,} transactions, "
            f"{split['frauds']:>5,} frauds ({split['fraud_rate']:.3%})"
        )

    print(f"\nPreferred model on validation: {metrics['preferred_model']}")
    dummy = metrics["dummy"]["test"]
    print(
        f"DummyClassifier on test: accuracy {dummy['accuracy']:.4f}, recall {dummy['recall']:.4f}, "
        f"caught {dummy['caught_fraud']:,}, missed {dummy['missed_fraud']:,}, "
        f"false alarms {dummy['false_alarms']:,}"
    )

    print("\nTest comparison")
    print(
        f"{'Model':<28} {'Cutoff':<8} {'Threshold':>11} {'AP':>7} {'Precision':>10} "
        f"{'Recall':>7} {'F2':>7} {'Caught':>8} {'Missed':>8} {'False alarms':>13}"
    )
    for name, result in metrics["models"].items():
        test = result["test"]
        for cutoff in ("default", "selected"):
            row = test[f"{cutoff}_threshold"]
            print(
                f"{name:<28} {cutoff:<8} {row['threshold']:>11.6g} "
                f"{test['average_precision']:>7.4f} {row['precision']:>10.4f} "
                f"{row['recall']:>7.4f} {row['f2']:>7.4f} {row['caught_fraud']:>8,} "
                f"{row['missed_fraud']:>8,} {row['false_alarms']:>13,}"
            )
    print(f"\nReports written to {output}")
