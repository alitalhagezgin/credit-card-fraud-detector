# Credit Card Fraud Detector

This command-line experiment measures how well models rank and detect fraud in highly imbalanced credit card transactions. It compares how many frauds each model catches and how many false alarms it raises at a threshold of 0.5 and at a threshold chosen on earlier data.

## Dataset

Download and extract `creditcard.csv` into `data/creditcard.csv` from the repository root. The provider lists 284,807 transactions and 492 frauds for the original release. The CLI calculates the transaction count, fraud count, and fraud rate from the file you supply. The JSON records these measurements under `dataset` and retains the published counts under `kaggle_reference`. [Credit Card Fraud Detection on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The CSV must contain `Time`, `V1` through `V28`, `Amount`, and `Class`. All values must be finite numbers, and `Class` must be `0` for normal or `1` for fraud. Create the `data` directory if needed. Git ignores the data and generated reports.

## Setup and run

Install Python 3.11. Run these commands from the repository root after placing the CSV as described above.

**Windows PowerShell**

Create `.venv` with `py -3.11 -m venv .venv` if Python 3.11 is registered with the Windows Python launcher. With a `uv`-managed Python installation, use `uv venv --seed --python 3.11 .venv` instead. Then run the following commands using the virtual environment's interpreter.

```powershell
.\.venv\Scripts\python.exe -m pip install ".[test]"
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m fraud_detector.train --data data/creditcard.csv --output artifacts
```

**macOS or Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install ".[test]"
python -m pytest
python -m fraud_detector.train --data data/creditcard.csv --output artifacts
```

The tests and GitHub Actions use synthetic transactions and run without the Kaggle CSV.

## Experiment design

1. Sort transactions by `Time`. Choose a boundary between timestamps nearest to 60% of the file, then choose the nearest available boundary to 80%, leaving at least one timestamp group in each split. If two boundaries are equally close, use the earlier one. Each split must contain both classes. The report includes the time ranges and observed class counts.
2. Fit every model on the same training split using `V1` through `V28` and `Amount`. The baseline is a `DummyClassifier` that predicts every transaction as normal. The learning models are Logistic Regression, Random Forest, and SMOTE + Logistic Regression. Both logistic models use identical classifier settings and fit their scalers on training rows. Random Forest uses the original feature scales. The imbalanced-learn pipeline applies SMOTE after scaling during fitting and uses up to five neighbors, limited by the size of the smaller training class. Stochastic steps use seed `42`. [imbalanced-learn pipeline documentation](https://imbalanced-learn.org/stable/references/generated/imblearn.pipeline.Pipeline.html)
3. For each learning model, score the validation rows and search the distinct probability scores for the threshold with the highest F2. Scores at or above the threshold trigger an alert. Ties favor higher precision, then a higher threshold. F2 gives recall more weight than precision. Select the preferred model by validation F2, then validation precision and Average Precision. If all three tie, the first model in the order listed above wins.
4. With model and threshold choices fixed, score the later test rows. Calculate Average Precision (AP) from the probability scores. Report precision, recall, F2, and a confusion matrix at each of the two thresholds. The dummy baseline shows how high accuracy can occur while catching zero frauds. [scikit-learn Average Precision documentation](https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.average_precision_score.html)

## Results

The Kaggle CSV used for this run contained 284,807 transactions and 492 frauds (0.173%). The chronological splits contained 170,882 training transactions with 360 frauds, 56,964 validation transactions with 57 frauds, and 56,961 test transactions with 75 frauds. The test fraud rate was 0.132%.

The all-normal `DummyClassifier` reached 99.87% test accuracy and 0% recall. It caught zero frauds, missed all 75, and raised zero false alarms.

| Model | Cutoff | Threshold | Test AP | Precision | Recall | F2 | Caught | Missed | False alarms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | Default | 0.500000 | 0.6964 | 0.7358 | 0.5200 | 0.5524 | 39 | 36 | 14 |
| Logistic Regression | Validation | 0.111296 | 0.6964 | 0.6750 | 0.7200 | 0.7105 | 54 | 21 | 26 |
| Random Forest | Default | 0.500000 | 0.7974 | 0.9623 | 0.6800 | 0.7224 | 51 | 24 | 2 |
| Random Forest | Validation | 0.167685 | 0.7974 | 0.7532 | 0.7733 | 0.7692 | 58 | 17 | 19 |
| SMOTE + Logistic Regression | Default | 0.500000 | 0.7541 | 0.0471 | 0.8933 | 0.1947 | 67 | 8 | 1,354 |
| SMOTE + Logistic Regression | Validation | 0.999974 | 0.7541 | 0.7606 | 0.7200 | 0.7278 | 54 | 21 | 17 |

Random Forest was selected with a validation F2 of 0.7759. On test, moving from its default threshold to its validation-selected threshold caught seven additional frauds and raised 17 additional false alarms.

At `0.5`, SMOTE + Logistic Regression caught 28 more frauds than plain Logistic Regression and raised 1,340 more false alarms. At their validation-selected thresholds, both models caught 54 frauds, with 17 false alarms after SMOTE and 26 without it. Test AP rose from 0.6964 to 0.7541 with SMOTE.

Rerun the training command to regenerate the comparison in the terminal. The full-precision thresholds and confusion matrices are in `metrics.json`.

| File under `artifacts/` | Contents |
| --- | --- |
| `split_summary.csv` | Transactions, frauds, fraud rate, and inclusive time range for each split |
| `class_distribution.png` | Normal and fraudulent transaction counts on a logarithmic scale |
| `test_precision_recall.png` | Test curves, validation-selected operating points, and a horizontal reference at the test fraud rate |
| `metrics.json` | Measured dataset and split summaries, validation results and preferred model, and all test metrics |

Confusion matrices list actual classes in rows and predicted classes in columns, in the order `[0, 1]`. Each matrix is `[[true negatives, false positives], [false negatives, true positives]]`. When a model raises zero alerts, the report records precision as zero.
