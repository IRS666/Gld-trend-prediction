import unittest

import numpy as np
import pandas as pd

from src.features import build_dataset


def make_prices(rows: int = 140) -> pd.DataFrame:
    index = np.arange(rows, dtype=float)
    close = 100.0 + index * 0.1 + np.sin(index / 4.0)
    return pd.DataFrame(
        {
            "Date": pd.date_range("2024-01-01", periods=rows, freq="B"),
            "Open": close - 0.2,
            "High": close + 0.8,
            "Low": close - 0.9,
            "Close": close,
            "Adj Close": close,
            "Volume": 1_000_000 + index * 1000 + np.cos(index) * 10_000,
        }
    )


class FeatureTests(unittest.TestCase):
    def test_target_matches_forward_return_rule(self) -> None:
        dataset, features = build_dataset(make_prices(), 5, 0.0, [3, 5, 10, 21])
        self.assertTrue(features)
        self.assertFalse(dataset[features].isna().any().any())
        self.assertTrue((dataset["target"] == (dataset["forward_return"] > 0).astype(int)).all())

    def test_features_do_not_change_when_only_future_prices_change(self) -> None:
        original = make_prices()
        altered = original.copy()
        altered.loc[altered.index[-5:], ["Open", "High", "Low", "Close", "Adj Close"]] *= 2
        first, features = build_dataset(original, 5, 0.0, [3, 5, 10, 21])
        second, _ = build_dataset(altered, 5, 0.0, [3, 5, 10, 21])
        shared_dates = first["Date"].isin(second["Date"])
        comparison_dates = first.loc[shared_dates, "Date"].iloc[:-5]
        left = first.set_index("Date").loc[comparison_dates, features]
        right = second.set_index("Date").loc[comparison_dates, features]
        pd.testing.assert_frame_equal(left, right)


if __name__ == "__main__":
    unittest.main()
