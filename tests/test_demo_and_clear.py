"""Offline tests for the simulated demo index and for clearing stored data."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src" / "dashboard")]

import config
import data_store
import index_engine
from src import demo_data


class ClearStoredDataTest(unittest.TestCase):
    """A project copy with a second project next to it that must survive."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name) / "project"
        self.other = Path(tmp.name) / "other_project" / "data" / "processed"
        for folder in (self.repo / "data" / "processed", self.other):
            for key in ("demo", "sp500"):
                (folder / key / "members").mkdir(parents=True)
                (folder / key / "members" / "file.csv").write_text("x")
        self.processed = self.repo / "data" / "processed"
        patch = mock.patch.object(config, "REPO_ROOT", self.repo)
        patch.start()
        self.addCleanup(patch.stop)

    def link(self, link: Path, target: Path) -> None:
        """Create a junction on Windows (no admin rights needed), else a symlink."""
        if sys.platform == "win32":
            subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                           check=True, capture_output=True)
            self.addCleanup(lambda: link.is_junction() and link.rmdir())
        else:
            link.symlink_to(target, target_is_directory=True)

    def assert_other_project_intact(self):
        self.assertEqual(len(list(self.other.glob("*/members/file.csv"))), 2)

    def test_only_index_folders_in_this_project_are_removed(self):
        (self.processed / "notes").mkdir()
        (self.processed / "notes.txt").write_text("keep")
        (self.repo / "data" / "mine.csv").write_text("keep")
        self.assertEqual(data_store.clear_stored_data(), ["demo", "sp500"])
        self.assertEqual(sorted(p.name for p in self.processed.iterdir()), ["notes", "notes.txt"])
        self.assertTrue((self.repo / "data" / "mine.csv").exists())
        self.assert_other_project_intact()

    def test_redirected_data_folder_is_refused(self):
        for name in ("processed", "data"):
            with self.subTest(name):
                path = self.processed if name == "processed" else self.repo / "data"
                path.rename(path.with_name(f"{name}_old"))
                self.link(path, self.other if name == "processed" else self.other.parent)
                with self.assertRaises(data_store.UnsafeDataPathError):
                    data_store.clear_stored_data()
                self.assert_other_project_intact()
                path.rmdir() if path.is_junction() else path.unlink()
                path.with_name(f"{name}_old").rename(path)

    def test_linked_index_folder_is_left_alone(self):
        self.link(self.processed / "dow30", self.other / "sp500")
        self.assertEqual(data_store.clear_stored_data(), ["demo", "sp500"])
        self.assert_other_project_intact()

    def test_link_inside_an_index_folder_is_not_followed(self):
        self.link(self.processed / "demo" / "linked", self.other)
        data_store.clear_stored_data()
        self.assertFalse((self.processed / "demo").exists())
        self.assert_other_project_intact()

    def test_nothing_stored(self):
        data_store.clear_stored_data()
        self.assertEqual(data_store.clear_stored_data(), [])


class DemoDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.folder = demo_data.generate(Path(cls.tmp.name))

    def test_shipped_files_match_the_generator(self):
        shipped = config.PROCESSED_DIR / config.DEMO_INDEX
        if not shipped.exists():
            self.skipTest("demo data has been cleared")
        made = {p.relative_to(self.folder): p.read_bytes().replace(b"\r\n", b"\n")
                for p in self.folder.rglob("*") if p.is_file()}
        kept = {p.relative_to(shipped): p.read_bytes().replace(b"\r\n", b"\n")
                for p in shipped.rglob("*") if p.is_file()}
        self.assertEqual(made, kept)

    def test_companies_cannot_be_mistaken_for_real_ones(self):
        for path in (self.folder / "members").glob("*.csv"):
            members = pd.read_csv(path)
            self.assertEqual(len(members), demo_data.N_MEMBERS)
            self.assertTrue(members["ticker"].str.endswith(".SIM").all())
            self.assertTrue(members["ISIN"].str.fullmatch(r"ZZ\d{10}").all())
            self.assertAlmostEqual(members["Index Weight (%)"].sum(), 100, places=3)

    def test_backtest_without_exclusions_follows_the_index(self):
        patches = [
            mock.patch.dict(config.MEMBERS_DIR, demo=self.folder / "members"),
            mock.patch.dict(config.RETURNS_DIR, demo=self.folder / "returns"),
            mock.patch.dict(config.OFFICIAL_INDEX_FILES, demo={
                "total_return": self.folder / "demo_total_ret_index_values.csv"}),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        for cached in (index_engine._load_returns_month_cached, index_engine.load_official_index_series):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)
        result = index_engine.build_index_series(
            "demo", demo_data.DEMO_START, demo_data.DEMO_END, [], "market_cap",
        )
        last = result.series.iloc[-1]
        self.assertEqual(result.biased_months, 0)
        self.assertAlmostEqual(last["custom_index"] / last["benchmark_index"], 1, delta=0.01)


if __name__ == "__main__":
    unittest.main()
