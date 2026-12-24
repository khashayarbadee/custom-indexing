"""Shared access to the monthly member snapshot CSVs.

Every reader goes through :func:`read_members_csv`. Pandas treats the text
``NA`` as a missing value by default, which silently drops National Bank of
Canada (TSX: NA) from any index that holds it. The columns are described in
``docs/data_format.md``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

WEIGHT_COL = "Index Weight (%)"

# How a snapshot's weights were obtained. The dashboard warns about snapshots
# that do not say, because their weights may not belong to that date.
SOURCE_COL = "Weight Source"
SOURCE_OFFICIAL = "official"  # published by the index provider for that date
SOURCE_DRIFTED = "drifted"  # last official weights moved by daily returns

FACTOR_COLUMNS = [
    "Quality", "Value", "Growth", "Momentum", "Size", "Volatility",
    "Dividend Yield", "Beta", "Liquidity", "Profitability", "Leverage",
]
MEMBER_COLUMNS = [
    "date", "ticker", "Price", "Shares Outstanding", "ISIN", "Full Company Name",
    "GICS Sector", "Industry Group", WEIGHT_COL, SOURCE_COL, *FACTOR_COLUMNS,
]

# Everything pandas would treat as missing, except the ticker-like "NA".
_NA_VALUES = ["", "#N/A", "N/A", "NaN", "nan", "None", "null"]


def read_members_csv(path: str | Path) -> pd.DataFrame:
    """Read a member snapshot, keeping ``NA`` as a valid ticker."""
    return pd.read_csv(path, keep_default_na=False, na_values=_NA_VALUES)


def is_point_in_time(df: pd.DataFrame) -> bool:
    """Return True if the snapshot reflects the index as it was on its date."""
    return SOURCE_COL in df.columns and bool(df[SOURCE_COL].notna().all())
