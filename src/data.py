from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


REQUIRED_COLUMNS = ("Date", "Open", "High", "Low", "Close", "Volume")


@dataclass(frozen=True)
class ChronologicalSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    dropped_for_purge: int


def _flatten_download_columns(frame: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if not isinstance(frame.columns, pd.MultiIndex):
        return frame

    level_zero = frame.columns.get_level_values(0)
    if ticker in level_zero:
        return frame[ticker]

    flattened = frame.copy()
    flattened.columns = [str(column[0]) for column in flattened.columns]
    return flattened


def download_prices(
    ticker: str,
    start: str,
    end: str | None = None,
    destination: str | Path | None = None,
) -> pd.DataFrame:
    """Download unmodified daily prices at run time; raw data is not versioned."""
    try:
        import yfinance as yf
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency guard
        raise ModuleNotFoundError("Install dependencies with: pip install -r requirements.txt") from exc

    frame = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=False,
        actions=False,
        progress=False,
        threads=False,
    )
    if frame.empty:
        raise ValueError(f"No daily data returned for {ticker}.")

    frame = _flatten_download_columns(frame, ticker).reset_index()
    if "Adj Close" not in frame.columns:
        frame["Adj Close"] = frame["Close"]

    frame = frame[[*REQUIRED_COLUMNS, "Adj Close"]]
    if destination is not None:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    return frame


def load_prices(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Input data not found: {source}")
    return pd.read_csv(source)


def clean_ohlcv(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate OHLCV fields and return chronological, duplicate-free observations."""
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = frame.copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce", utc=True).dt.tz_localize(None).dt.normalize()
    numeric = ["Open", "High", "Low", "Close", "Volume"]
    if "Adj Close" not in data.columns:
        data["Adj Close"] = data["Close"]
    numeric.append("Adj Close")
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    report: dict[str, Any] = {
        "rows_received": int(len(data)),
        "duplicate_dates": int(data.duplicated("Date").sum()),
        "rows_with_missing_values": int(data[[*REQUIRED_COLUMNS, "Adj Close"]].isna().any(axis=1).sum()),
    }

    data = data.dropna(subset=[*REQUIRED_COLUMNS, "Adj Close"])
    data = data.sort_values("Date").drop_duplicates("Date", keep="last")
    invalid = (
        (data[["Open", "High", "Low", "Close", "Adj Close"]] <= 0).any(axis=1)
        | (data["Volume"] < 0)
        | (data["High"] < data["Low"])
        | (data["Open"] > data["High"])
        | (data["Open"] < data["Low"])
        | (data["Close"] > data["High"])
        | (data["Close"] < data["Low"])
    )
    report["invalid_rows_removed"] = int(invalid.sum())
    data = data.loc[~invalid, [*REQUIRED_COLUMNS, "Adj Close"]].reset_index(drop=True)
    if data.empty:
        raise ValueError("No valid OHLCV rows remain after cleaning.")

    report.update(
        {
            "rows_after_cleaning": int(len(data)),
            "first_date": data["Date"].min().date().isoformat(),
            "last_date": data["Date"].max().date().isoformat(),
        }
    )
    return data, report


def chronological_split(
    frame: pd.DataFrame,
    train_fraction: float,
    validation_fraction: float,
    purge_gap: int,
) -> ChronologicalSplit:
    """Create ordered partitions and purge observations before each boundary."""
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Split fractions must be between zero and one.")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must sum to less than one.")
    if purge_gap < 0:
        raise ValueError("purge_gap cannot be negative.")

    count = len(frame)
    train_boundary = int(count * train_fraction)
    validation_boundary = int(count * (train_fraction + validation_fraction))
    train_stop = train_boundary - purge_gap
    validation_stop = validation_boundary - purge_gap
    if train_stop <= 0 or validation_stop <= train_boundary or validation_boundary >= count:
        raise ValueError("Dataset is too small for the requested split and purge gap.")

    return ChronologicalSplit(
        train=frame.iloc[:train_stop].copy(),
        validation=frame.iloc[train_boundary:validation_stop].copy(),
        test=frame.iloc[validation_boundary:].copy(),
        dropped_for_purge=purge_gap * 2,
    )
