"""Offline tests that open the dashboard page itself, as shipped."""

import sys
import unittest
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src" / "dashboard")]

import config

CONNECTOR = "src.data_fetcher.panel"


class DashboardTest(unittest.TestCase):
    def setUp(self):
        if not config.MEMBERS_DIR[config.DEMO_INDEX].exists():
            self.skipTest("demo data has been cleared")
        # Behave as if no market data connector is installed.
        sys.modules[CONNECTOR] = None
        self.addCleanup(sys.modules.pop, CONNECTOR)
        page = ROOT / "src" / "dashboard" / "Index_Builder.py"
        self.app = AppTest.from_file(str(page), default_timeout=60).run()

    def test_optimizer_backtest_on_the_demo(self):
        next(s for s in self.app.selectbox if "weighting" in s.label).set_value("risk_factor")
        next(m for m in self.app.multiselect if "sectors" in m.label).set_value(["Energy"])
        self.app.run()
        next(b for b in self.app.button if "Calculate" in b.label).click().run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.warning)
        self.assertTrue(self.app.metric)

    def test_no_download_section_without_a_connector(self):
        self.assertFalse(self.app.exception)
        self.assertEqual([b.label for b in self.app.button], ["🗑️ Clear stored data", "📊 Calculate"])
        self.assertFalse([e.label for e in self.app.expander if "Download" in e.label])

    def test_page_opens_when_nothing_is_stored(self):
        with mock.patch.object(config, "PROCESSED_DIR", ROOT / "missing"), \
                mock.patch.dict(config.MEMBERS_DIR, demo=ROOT / "missing"), \
                mock.patch.dict(config.RETURNS_DIR, demo=ROOT / "missing"):
            self.app.run()
        self.assertFalse(self.app.exception)
        self.assertIn("Restore demo", [b.label for b in self.app.button])
        self.assertTrue(self.app.info)


if __name__ == "__main__":
    unittest.main()
