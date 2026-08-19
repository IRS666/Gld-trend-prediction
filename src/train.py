from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from xgboost import XGBClassifier

from .data import chronological_split, clean_ohlcv, download_prices, load_prices
from .evaluate import classification_metrics, feature_importance, save_evaluation, select_threshold
from .features import build_dataset
from .selection import apply_clip_bounds, fit_clip_bounds, select_features


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)


def run(config_path: str | Path, data_override: str | Path | None = None) -> dict[str, Any]:
    config_file = Path(config_path).resolve()
    project_root = config_file.parent.parent
    config = load_config(config_file)
    random_state = int(config["project"]["random_state"])
    output_dir = project_root / config["project"]["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    configured_data_path = project_root / config["data"]["local_path"]
    if data_override is not None:
        raw = load_prices(data_override)
        data_source = "local CSV supplied at run time"
    elif configured_data_path.exists():
        raw = load_prices(configured_data_path)
        data_source = str(configured_data_path)
    else:
        raw = download_prices(
            ticker=config["data"]["ticker"],
            start=config["data"]["start"],
            end=config["data"].get("end"),
            destination=configured_data_path,
        )
        data_source = "downloaded at run time"

    prices, quality_report = clean_ohlcv(raw)
    horizon = int(config["target"]["horizon_days"])
    dataset, feature_names = build_dataset(
        prices,
        horizon_days=horizon,
        return_threshold=float(config["target"]["return_threshold"]),
        windows=config["features"]["windows"],
    )

    split_config = config["split"]
    purge_gap = int(split_config["purge_gap"])
    if purge_gap < horizon:
        raise ValueError("purge_gap must be at least the forecast horizon.")
    partitions = chronological_split(
        dataset,
        train_fraction=float(split_config["train_fraction"]),
        validation_fraction=float(split_config["validation_fraction"]),
        purge_gap=purge_gap,
    )

    X_train_raw = partitions.train[feature_names]
    X_validation_raw = partitions.validation[feature_names]
    X_test_raw = partitions.test[feature_names]
    y_train = partitions.train["target"]
    y_validation = partitions.validation["target"]
    y_test = partitions.test["target"]

    bounds = fit_clip_bounds(
        X_train_raw,
        lower=float(config["features"]["clip_lower_quantile"]),
        upper=float(config["features"]["clip_upper_quantile"]),
    )
    X_train = apply_clip_bounds(X_train_raw, bounds)
    X_validation = apply_clip_bounds(X_validation_raw, bounds)
    X_test = apply_clip_bounds(X_test_raw, bounds)

    selection = select_features(
        X_train,
        y_train,
        config=config["selection"],
        random_state=random_state,
        purge_gap=purge_gap,
    )
    selected = selection.selected_features
    selection.trace.to_csv(output_dir / "feature_selection_trace.csv", index=False)
    pd.DataFrame({"feature": selected}).to_csv(output_dir / "selected_features.csv", index=False)
    bounds.loc[selected].to_csv(output_dir / "clip_bounds.csv")

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=random_state,
        verbosity=0,
        n_jobs=1,
    )
    model_config = config["model"]
    cv = TimeSeriesSplit(n_splits=int(model_config["cv_splits"]), gap=purge_gap)
    search = RandomizedSearchCV(
        model,
        param_distributions=model_config["parameters"],
        n_iter=int(model_config["search_iterations"]),
        scoring="roc_auc",
        cv=cv,
        random_state=random_state,
        n_jobs=-1,
        refit=True,
        return_train_score=False,
    )
    search.fit(X_train[selected], y_train)

    validation_probability = search.best_estimator_.predict_proba(X_validation[selected])[:, 1]
    evaluation_config = config["evaluation"]
    threshold, threshold_search = select_threshold(
        y_validation,
        validation_probability,
        minimum=float(evaluation_config["threshold_min"]),
        maximum=float(evaluation_config["threshold_max"]),
        steps=int(evaluation_config["threshold_steps"]),
    )
    threshold_search.to_csv(output_dir / "validation_threshold_search.csv", index=False)
    validation_metrics = classification_metrics(y_validation, validation_probability, threshold)

    final_model = clone(search.best_estimator_)
    X_development = pd.concat([X_train[selected], X_validation[selected]], axis=0)
    y_development = pd.concat([y_train, y_validation], axis=0)
    final_model.fit(X_development, y_development)
    test_probability = final_model.predict_proba(X_test[selected])[:, 1]
    importance = feature_importance(final_model, selected)
    test_metrics = save_evaluation(
        output_dir=output_dir,
        dates=partitions.test["Date"],
        y_test=y_test,
        probability=test_probability,
        forward_return=partitions.test["forward_return"],
        threshold=threshold,
        importance=importance,
    )

    cv_results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    cv_results.to_csv(output_dir / "cv_search_results.csv", index=False)
    joblib.dump(
        {
            "model": final_model,
            "features": selected,
            "clip_bounds": bounds.loc[selected],
            "threshold": threshold,
            "horizon_days": horizon,
            "return_threshold": float(config["target"]["return_threshold"]),
        },
        output_dir / "model.joblib",
    )

    summary = {
        "project": "GLD trend prediction",
        "data_source": data_source,
        "ticker": config["data"]["ticker"],
        "forecast_horizon_days": horizon,
        "return_threshold": float(config["target"]["return_threshold"]),
        "feature_count_initial": len(feature_names),
        "feature_count_selected": len(selected),
        "selected_features": selected,
        "rows": {
            "clean_prices": len(prices),
            "modeling_dataset": len(dataset),
            "train": len(partitions.train),
            "validation": len(partitions.validation),
            "test": len(partitions.test),
            "purged": partitions.dropped_for_purge,
        },
        "dates": {
            "train_start": partitions.train["Date"].min().date().isoformat(),
            "train_end": partitions.train["Date"].max().date().isoformat(),
            "validation_start": partitions.validation["Date"].min().date().isoformat(),
            "validation_end": partitions.validation["Date"].max().date().isoformat(),
            "test_start": partitions.test["Date"].min().date().isoformat(),
            "test_end": partitions.test["Date"].max().date().isoformat(),
        },
        "best_cv_roc_auc": float(search.best_score_),
        "best_parameters": search.best_params_,
        "validation_roc_auc": float(roc_auc_score(y_validation, validation_probability)),
        "selected_threshold": threshold,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "data_quality": quality_report,
        "methodology_note": "The final test partition was not used for feature, model, or threshold selection.",
    }
    _save_json(output_dir / "run_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the GLD direction model.")
    parser.add_argument("--config", default="configs/base.yaml", help="Path to a YAML configuration file.")
    parser.add_argument("--data", default=None, help="Optional local OHLCV CSV; avoids downloading data.")
    arguments = parser.parse_args()
    summary = run(arguments.config, arguments.data)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
