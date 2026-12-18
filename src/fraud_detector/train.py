"""Command-line entry point for the fraud detection experiment."""

import argparse
from pathlib import Path

from fraud_detector.data import (
    LABEL_COLUMN,
    DataError,
    chronological_split,
    load_transactions,
    summarize_splits,
    summarize_transactions,
)
from fraud_detector.experiment import run_experiment
from fraud_detector.report import print_summary, write_artifacts

KAGGLE_REFERENCE = {
    "source": "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud",
    "expected_transactions": 284_807,
    "expected_frauds": 492,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a chronological fraud detection experiment.")
    parser.add_argument("--data", type=Path, default=Path("data/creditcard.csv"), help="Input CSV path")
    parser.add_argument("--output", type=Path, default=Path("artifacts"), help="Report directory")
    args = parser.parse_args()

    try:
        transactions = load_transactions(args.data)
        splits = chronological_split(transactions)
        experiment, test_scores = run_experiment(splits)
        metrics = {
            "dataset": summarize_transactions(transactions),
            "kaggle_reference": KAGGLE_REFERENCE,
            "splits": summarize_splits(splits),
            **experiment,
        }
        write_artifacts(args.output, metrics, splits["test"][LABEL_COLUMN].to_numpy(), test_scores)
    except DataError as error:
        parser.exit(2, f"Error: {error}\n")
    except OSError as error:
        parser.exit(1, f"Could not write reports to {args.output}: {error}\n")

    print_summary(metrics, args.output)


if __name__ == "__main__":
    main()
