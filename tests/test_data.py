import pytest

from fraud_detector.data import (
    REQUIRED_COLUMNS,
    DataError,
    chronological_split,
    load_transactions,
    summarize_transactions,
)


def test_loads_and_measures_csv(tmp_path, transactions):
    path = tmp_path / "creditcard.csv"
    transactions.to_csv(path, index=False)

    frame = load_transactions(path)

    assert list(frame.columns) == REQUIRED_COLUMNS
    assert summarize_transactions(frame) == {
        "transactions": 960,
        "frauds": 18,
        "fraud_rate": 18 / 960,
    }


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("Amount", float("nan"), "Missing values.*Amount"),
        ("V1", float("inf"), "Column V1.*finite numbers"),
        ("Class", 2, "Invalid Class labels"),
    ],
)
def test_rejects_invalid_values(tmp_path, transactions, column, value, message):
    path = tmp_path / "creditcard.csv"
    transactions.loc[0, column] = value
    transactions.to_csv(path, index=False)

    with pytest.raises(DataError, match=message):
        load_transactions(path)


def test_rejects_missing_and_unexpected_columns(tmp_path, transactions):
    path = tmp_path / "creditcard.csv"
    transactions.rename(columns={"Time": "Timestamp"}).to_csv(path, index=False)

    with pytest.raises(DataError, match="Invalid CSV schema.*missing columns: Time.*Timestamp"):
        load_transactions(path)


def test_reports_missing_file(tmp_path):
    with pytest.raises(DataError, match="Data file not found.*creditcard.csv"):
        load_transactions(tmp_path / "creditcard.csv")


def test_chronological_split_keeps_whole_timestamps(transactions):
    splits = chronological_split(transactions)
    train, validation, test = splits.values()

    assert [len(split) for split in splits.values()] == [574, 196, 190]
    assert [int(split["Class"].sum()) for split in splits.values()] == [11, 4, 3]
    assert train["Time"].max() < validation["Time"].min()
    assert validation["Time"].max() < test["Time"].min()
    for split in splits.values():
        assert split["Time"].is_monotonic_increasing
        assert set(split["Class"]) == {0, 1}


def test_split_identifies_a_slice_without_both_classes(transactions):
    transactions.loc[transactions["Time"] >= 110, "Class"] = 0

    with pytest.raises(DataError, match="test split has 190 transactions and 0 frauds"):
        chronological_split(transactions)
