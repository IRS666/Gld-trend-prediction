from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true: pd.Series, probability: np.ndarray, threshold: float) -> dict[str, Any]:
    prediction = (probability >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, prediction).tolist(),
    }


def select_threshold(
    y_validation: pd.Series,
    probability: np.ndarray,
    minimum: float,
    maximum: float,
    steps: int,
) -> tuple[float, pd.DataFrame]:
    """Choose a classification threshold on validation data, never test data."""
    if steps < 2 or not 0 < minimum < maximum < 1:
        raise ValueError("Invalid threshold search range.")
    rows = []
    for threshold in np.linspace(minimum, maximum, steps):
        prediction = (probability >= threshold).astype(int)
        rows.append(
            {
                "threshold": float(threshold),
                "balanced_accuracy": float(balanced_accuracy_score(y_validation, prediction)),
                "f1": float(f1_score(y_validation, prediction, zero_division=0)),
            }
        )
    search = pd.DataFrame(rows).sort_values(
        ["balanced_accuracy", "f1", "threshold"], ascending=[False, False, True]
    )
    return float(search.iloc[0]["threshold"]), search.sort_values("threshold")


def feature_importance(model: Any, feature_names: list[str]) -> pd.Series:
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "coef_"):
        values = np.abs(model.coef_[0])
    else:
        return pd.Series(dtype=float)
    return pd.Series(values, index=feature_names, name="importance").sort_values(ascending=False)


def save_evaluation(
    output_dir: str | Path,
    dates: pd.Series,
    y_test: pd.Series,
    probability: np.ndarray,
    forward_return: pd.Series,
    threshold: float,
    importance: pd.Series,
) -> dict[str, Any]:
    output = Path(output_dir)
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    metrics = classification_metrics(y_test, probability, threshold)
    prediction = (probability >= threshold).astype(int)
    pd.DataFrame(
        {
            "date": pd.to_datetime(dates).dt.strftime("%Y-%m-%d").to_numpy(),
            "actual": y_test.to_numpy(),
            "probability": probability,
            "prediction": prediction,
            "forward_return": forward_return.to_numpy(),
        }
    ).to_csv(output / "test_predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    RocCurveDisplay.from_predictions(y_test, probability, name="XGBoost", ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_title("Final Test ROC Curve")
    fig.tight_layout()
    fig.savefig(figures / "roc_curve.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_test, prediction, cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(f"Final Test Confusion Matrix (threshold={threshold:.3f})")
    fig.tight_layout()
    fig.savefig(figures / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    if not importance.empty:
        top = importance.head(15).sort_values()
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh(top.index, top.values, color="darkgoldenrod")
        ax.set_xlabel("Model importance")
        ax.set_title("Top Final-Model Features")
        fig.tight_layout()
        fig.savefig(figures / "feature_importance.png", dpi=180)
        plt.close(fig)
        importance.to_csv(output / "feature_importance.csv")

    with (output / "test_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    return metrics
