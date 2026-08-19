import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from src.data import chronological_split, clean_ohlcv, download_prices


class DataTests(unittest.TestCase):
    def test_clean_ohlcv_removes_duplicates_and_invalid_rows(self) -> None:
        frame = pd.DataFrame(
            {
                "Date": ["2024-01-02", "2024-01-02", "2024-01-03"],
                "Open": [100.0, 101.0, -1.0],
                "High": [102.0, 103.0, 2.0],
                "Low": [99.0, 100.0, 1.0],
                "Close": [101.0, 102.0, 1.5],
                "Adj Close": [101.0, 102.0, 1.5],
                "Volume": [10, 12, 10],
            }
        )
        clean, report = clean_ohlcv(frame)
        self.assertEqual(len(clean), 1)
        self.assertEqual(clean.iloc[0]["Close"], 102.0)
        self.assertEqual(report["duplicate_dates"], 1)
        self.assertEqual(report["invalid_rows_removed"], 1)

    def test_chronological_split_inserts_two_purge_gaps(self) -> None:
        frame = pd.DataFrame({"value": range(100)})
        result = chronological_split(frame, 0.6, 0.2, purge_gap=5)
        self.assertEqual(result.train["value"].iloc[-1], 54)
        self.assertEqual(result.validation["value"].iloc[0], 60)
        self.assertEqual(result.validation["value"].iloc[-1], 74)
        self.assertEqual(result.test["value"].iloc[0], 80)
        self.assertEqual(result.dropped_for_purge, 10)

    def test_invalid_split_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            chronological_split(pd.DataFrame({"value": range(20)}), 0.8, 0.2, purge_gap=5)

    def test_downloader_normalizes_provider_frame(self) -> None:
        provider_frame = pd.DataFrame(
            {
                "Open": [100.0],
                "High": [102.0],
                "Low": [99.0],
                "Close": [101.0],
                "Adj Close": [101.0],
                "Volume": [1000],
            },
            index=pd.DatetimeIndex(["2024-01-02"], name="Date"),
        )
        fake_yfinance = SimpleNamespace(download=lambda *args, **kwargs: provider_frame)
        with patch.dict("sys.modules", {"yfinance": fake_yfinance}):
            result = download_prices("GLD", "2024-01-01")
        self.assertEqual(result.columns.tolist(), ["Date", "Open", "High", "Low", "Close", "Volume", "Adj Close"])
        self.assertEqual(result.iloc[0]["Close"], 101.0)


if __name__ == "__main__":
    unittest.main()
