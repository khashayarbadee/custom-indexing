"""Offline tests for the weighting methods and for reading data files."""

import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src" / "dashboard")]

import config
import index_engine
import optimizer
from src.member_files import WEIGHT_COL, read_members_csv


class WeightingTest(unittest.TestCase):
    def test_weights_come_from_index_weight_not_price(self):
        members = pd.DataFrame({
            "ticker": ["A", "B", "C"], "ISIN": ["1", "2", "3"],
            "Full Company Name": ["A", "B", "C"], "GICS Sector": ["X", "X", "Y"],
            "Industry Group": ["X", "X", "Y"], "Price": [1.0, 999.0, None],
            "Shares Outstanding": [1.0, 999.0, None], WEIGHT_COL: [60.0, 20.0, 20.0],
        })
        out = index_engine.compute_custom_weights(members, set(), "market_cap")
        self.assertEqual(out.set_index("ticker")["weight"].round(6).to_dict(), {"A": .6, "B": .2, "C": .2})
        out = index_engine.compute_custom_weights(members, {"A"}, "sector_matched")
        self.assertEqual(out.set_index("ticker")["weight"].round(6).to_dict(), {"B": .8, "C": .2})

    def test_holiday_return_from_one_company_is_ignored(self):
        weights = pd.DataFrame({"ISIN": ["1", "2"], "weight": [0.9, 0.1]})
        self.assertIsNone(index_engine._weighted_return(weights, pd.Series({"1": None, "2": 5.0})))
        self.assertAlmostEqual(
            index_engine._weighted_return(weights, pd.Series({"1": 1.0, "2": None})), 0.01,
        )


class OptimizerTest(unittest.TestCase):
    def setUp(self):
        self.members = index_engine.latest_membership_snapshot("demo")
        if self.members is None:
            self.skipTest("demo data has been cleared")

    def test_excluded_stocks_get_no_weight_and_weights_sum_to_one(self):
        largest = set(self.members.nlargest(3, WEIGHT_COL)["ticker"])
        out = optimizer.solve_risk_factor_weights(self.members, largest)
        self.assertFalse(largest & set(out["ticker"]))
        self.assertTrue((out["weight"] > 0).all())
        self.assertAlmostEqual(out["weight"].sum(), 1, places=9)

    def test_optimizer_beats_simple_redistribution_on_its_objective(self):
        largest = set(self.members.nlargest(3, WEIGHT_COL)["ticker"])

        def objective(weights):
            gaps = optimizer.achieved_deviations(self.members, weights)
            return (.25 * gaps["sector_deviation"] + .25 * gaps["industry_deviation"]
                    + .5 * gaps["factor_deviation"])

        best = objective(index_engine.compute_custom_weights(self.members, largest, "risk_factor"))
        for method in ("market_cap", "equal", "sector_matched", "industry_matched"):
            other = index_engine.compute_custom_weights(self.members, largest, method)
            self.assertLess(best, objective(other), method)


class DataFileTest(unittest.TestCase):
    def test_na_is_a_ticker(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.csv"
            path.write_text("ticker,ISIN,Beta\nNA,1,1\nABC,2,\nXYZ,3,#N/A\n")
            df = read_members_csv(path)
        self.assertEqual(df["ticker"].tolist(), ["NA", "ABC", "XYZ"])
        self.assertEqual(df["Beta"].isna().tolist(), [False, True, True])

    def test_empty_index_gives_an_empty_result(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(config.MEMBERS_DIR, dow30=Path(tmp)), \
                mock.patch.dict(config.RETURNS_DIR, dow30=Path(tmp)):
            result = index_engine.build_index_series(
                "dow30", date(2026, 1, 1), date(2026, 2, 1), [], "market_cap",
            )
            self.assertIsNone(index_engine.available_dates("dow30"))
        self.assertTrue(result.series.empty)

    def test_files_with_only_the_required_columns(self):
        """The columns that docs/data_format.md calls required are enough."""
        with tempfile.TemporaryDirectory() as tmp:
            members, returns = Path(tmp) / "members", Path(tmp) / "returns"
            members.mkdir()
            (returns / "2026-01").mkdir(parents=True)
            (members / "dow30_memb_2026_01_01.csv").write_text(
                "ticker,ISIN,Full Company Name,GICS Sector,Industry Group,Price,Index Weight (%)\n"
                "AAA,ZZ1,A,X,X,,75\nBBB,ZZ2,B,Y,Y,,25\n")
            (returns / "2026-01" / "daily_returns_2026_01.csv").write_text(
                "date,ZZ1,ZZ2\n2026-01-05,0,0\n2026-01-06,1,-1\n")
            with mock.patch.dict(config.MEMBERS_DIR, dow30=members), \
                    mock.patch.dict(config.RETURNS_DIR, dow30=returns), \
                    mock.patch.dict(config.OFFICIAL_INDEX_FILES, dow30={}):
                index_engine._load_returns_month_cached.cache_clear()
                self.addCleanup(index_engine._load_returns_month_cached.cache_clear)
                result = index_engine.build_index_series(
                    "dow30", date(2026, 1, 5), date(2026, 1, 6), ["AAA"], "market_cap",
                )
        last = result.series.iloc[-1]
        self.assertAlmostEqual(last["custom_index"], 99.0)
        self.assertAlmostEqual(last["benchmark_index"], 100.5)
        self.assertEqual(result.biased_months, 1)  # the weights have no stated source


if __name__ == "__main__":
    unittest.main()
