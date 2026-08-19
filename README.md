# GLD Trend Prediction

An independent, reproducible machine-learning project that investigates whether
market-derived features contain information about the direction of SPDR Gold
Shares (`GLD`) over the next five trading days.

This repository is designed as a portfolio project. It contains no course or
assessment material, no proprietary prompt, and no redistributed market-data
file.

## What the project demonstrates

- validation and cleaning of daily OHLCV data;
- leakage-safe feature engineering from information available at prediction time;
- filter, wrapper, and embedded feature selection;
- chronological train/validation/test splitting with a purge gap;
- XGBoost tuning with gap-aware time-series cross-validation;
- validation-only probability-threshold selection;
- one-time final test evaluation with ROC-AUC, balanced accuracy, F1, a
  confusion matrix, and a ROC curve.

## Validation design

The forecast horizon is fixed before modelling. Observations are divided in
chronological order:

```text
training data | purge gap | validation data | purge gap | final test data
```

Feature selection and hyperparameter tuning use only the training period. The
classification threshold is selected only on the validation period. The final
test period is evaluated once after all modelling choices are frozen.

The purge gap defaults to the five-day forecast horizon so that labels near a
split boundary do not overlap the following partition.

## Repository layout

```text
configs/base.yaml       Experiment settings
src/data.py             Downloading, validation, and chronological splitting
src/features.py         Past-looking market feature construction
src/selection.py        Filter, RFECV, and L1 feature-selection funnel
src/train.py            End-to-end training entry point
src/evaluate.py         Metrics, plots, and saved evaluation artifacts
reports/                Generated summaries and figures
tests/                  Unit tests for features, splits, and evaluation
```

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run the experiment

To download GLD prices at run time and execute the pipeline:

```bash
python -m src.train --config configs/base.yaml
```

To use a local OHLCV file instead:

```bash
python -m src.train --config configs/base.yaml --data path/to/gld.csv
```

The input CSV must contain `Date`, `Open`, `High`, `Low`, `Close`, and `Volume`.
An `Adj Close` column is optional; `Close` is used when it is absent.

Generated outputs include:

- `reports/run_summary.json`
- `reports/selected_features.csv`
- `reports/test_predictions.csv`
- `reports/figures/roc_curve.png`
- `reports/figures/confusion_matrix.png`
- `reports/figures/feature_importance.png`

Raw downloaded data and serialized models are intentionally ignored by Git.

## Reproduced result

The checked-in report artifacts were generated with the frozen configuration
using 1,601 daily observations from 2020-01-02 through 2026-05-15.

| Metric | Validation | Final test |
| --- | ---: | ---: |
| ROC-AUC | 0.5834 | 0.5861 |
| Balanced accuracy | 0.6003 | 0.5442 |
| F1 | 0.5759 | 0.4336 |

The test result is deliberately reported without searching for a better test
period, horizon, feature count, or threshold. See [the experiment report](reports/README.md)
for the split dates and limitations.

![Final test ROC curve](reports/figures/roc_curve.png)

## Tests

```bash
python -m unittest discover -s tests -v
```

## Interpretation

Financial returns are noisy. A ROC-AUC above 0.5 is not, by itself, evidence of
an economically useful trading strategy. This project evaluates a prediction
pipeline, not profitability. A production extension should add rolling
walk-forward evaluation, transaction costs, position sizing, and risk limits.

## Data and licensing

The downloader uses `yfinance` to obtain data at run time. Users are responsible
for complying with the data provider's terms. No market data is distributed in
this repository. The MIT license covers the source code in this repository, not
third-party data or trademarks.

## Disclaimer

This project is for educational and research purposes only. It is not investment
advice and does not recommend buying or selling any security.
