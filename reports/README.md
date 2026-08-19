# Experiment report

This directory contains artifacts produced by the leakage-aware configuration in
`configs/base.yaml`. The input price file is intentionally not included.

## Frozen validation design

- Target: whether the five-trading-day forward GLD return is positive.
- Split: 60% training, 20% validation, 20% final test, in chronological order.
- Purge: five observations before each partition boundary.
- Feature and hyperparameter selection: training period only.
- Probability threshold selection: validation period only.
- Final test: evaluated after every modelling choice was fixed.

## Latest reproducibility run

The current artifacts were generated from 1,601 daily observations spanning
2020-01-02 through 2026-05-15.

| Metric | Validation | Final test |
| --- | ---: | ---: |
| ROC-AUC | 0.5834 | 0.5861 |
| Balanced accuracy | 0.6003 | 0.5442 |
| F1 | 0.5759 | 0.4336 |

Training time-series cross-validation ROC-AUC was 0.5921. Eight features were
retained from an initial universe of 98. The classification threshold of 0.605
was chosen on validation data.

These results indicate weak ranking information, not a deployable trading edge.
No trading costs, position sizing, or portfolio-risk model are included.

See `run_summary.json` for the full configuration outcome and
`feature_selection_trace.csv` for the complete feature-selection audit trail.
