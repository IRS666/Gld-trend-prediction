from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import RFECV, VarianceThreshold, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class SelectionResult:
    selected_features: list[str]
    trace: pd.DataFrame


def fit_clip_bounds(X: pd.DataFrame, lower: float, upper: float) -> pd.DataFrame:
    if not 0 <= lower < upper <= 1:
        raise ValueError("Clipping quantiles must satisfy 0 <= lower < upper <= 1.")
    bounds = pd.DataFrame(index=X.columns)
    bounds["lower"] = X.quantile(lower)
    bounds["upper"] = X.quantile(upper)
    return bounds


def apply_clip_bounds(X: pd.DataFrame, bounds: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(bounds.index) - set(X.columns))
    if missing:
        raise ValueError(f"Columns missing when applying clipping bounds: {missing}")
    clipped = X.copy()
    for feature in bounds.index:
        clipped[feature] = clipped[feature].clip(bounds.at[feature, "lower"], bounds.at[feature, "upper"])
    return clipped


def _correlation_keep(X: pd.DataFrame, threshold: float) -> list[str]:
    correlation = X.corr().abs()
    upper = correlation.where(np.triu(np.ones(correlation.shape), k=1).astype(bool))
    remove = {column for column in upper.columns if (upper[column] > threshold).any()}
    return [column for column in X.columns if column not in remove]


def select_features(
    X: pd.DataFrame,
    y: pd.Series,
    config: dict[str, Any],
    random_state: int,
    purge_gap: int,
) -> SelectionResult:
    """Apply filter, wrapper, and embedded selection using training data only."""
    variance = VarianceThreshold(threshold=1e-10).fit(X)
    variance_keep = X.columns[variance.get_support()].tolist()
    correlation_keep = _correlation_keep(
        X[variance_keep], float(config["correlation_threshold"])
    )

    mutual_information = pd.Series(
        mutual_info_classif(X[correlation_keep], y, random_state=random_state),
        index=correlation_keep,
    ).sort_values(ascending=False)
    filter_count = min(int(config["filter_top_k"]), len(mutual_information))
    filter_keep = mutual_information.head(filter_count).index.tolist()

    minimum = min(int(config["wrapper_min_features"]), len(filter_keep))
    cv = TimeSeriesSplit(n_splits=int(config["cv_splits"]), gap=purge_gap)
    wrapper_model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    solver="liblinear",
                    max_iter=5000,
                    random_state=random_state,
                ),
            ),
        ]
    )
    wrapper = RFECV(
        estimator=wrapper_model,
        step=2,
        min_features_to_select=max(1, minimum),
        cv=cv,
        scoring="roc_auc",
        importance_getter="named_steps.model.coef_",
        n_jobs=-1,
    )
    wrapper.fit(X[filter_keep], y)
    wrapper_keep = X[filter_keep].columns[wrapper.support_].tolist()

    scaler = StandardScaler()
    scaled = scaler.fit_transform(X[wrapper_keep])
    embedded = LogisticRegression(
        penalty="l1",
        C=float(config["l1_c"]),
        class_weight="balanced",
        solver="liblinear",
        max_iter=5000,
        random_state=random_state,
    ).fit(scaled, y)
    coefficients = pd.Series(np.abs(embedded.coef_[0]), index=wrapper_keep).sort_values(ascending=False)
    embedded_keep = coefficients[coefficients > 0].index.tolist()
    if len(embedded_keep) < minimum:
        embedded_keep = coefficients.head(minimum).index.tolist()

    trace = pd.DataFrame({"feature": X.columns})
    trace["passed_variance"] = trace["feature"].isin(variance_keep)
    trace["passed_correlation"] = trace["feature"].isin(correlation_keep)
    trace["mutual_information"] = trace["feature"].map(mutual_information).fillna(0.0)
    trace["selected_filter"] = trace["feature"].isin(filter_keep)
    trace["selected_wrapper"] = trace["feature"].isin(wrapper_keep)
    trace["embedded_coefficient"] = trace["feature"].map(coefficients).fillna(0.0)
    trace["selected_final"] = trace["feature"].isin(embedded_keep)
    return SelectionResult(embedded_keep, trace)
