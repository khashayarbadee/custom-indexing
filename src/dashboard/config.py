"""
Dashboard constants and paths.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths, relative to the repository root
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"

# Processed-data locations follow one convention for every index:
# data/processed/<index>/<members|returns> and <index>_... filenames.
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_FILE_PREFIXES = {
    "demo": "demo",
    "sp500": "sp500",
    "nasdaq100": "nasdaq100",
    "dow30": "dow30",
    "sptsx": "sptsx",
    "sptsx60": "sptsx60",
    "mxca": "mxca",
}
MEMBERS_DIR = {
    key: PROCESSED_DIR / key / "members" for key in INDEX_FILE_PREFIXES
}
RETURNS_DIR = {
    key: PROCESSED_DIR / key / "returns" for key in INDEX_FILE_PREFIXES
}

# Official, pre-computed index level series (Date, Adj Close, Close, High,
# Low, Open, Volume — Yahoo-Finance-style). Used as the benchmark instead
# of reconstructing it from daily weights x returns, since these are
# treated as the authoritative numbers. Only the excluded/custom index
# still has to be built by hand, since there's no official version of that.
OFFICIAL_INDEX_FILES = {
    key: {
        "price_return": PROCESSED_DIR / key / f"{prefix}_price_ret_index_values.csv",
        "total_return": PROCESSED_DIR / key / f"{prefix}_total_ret_index_values.csv",
    }
    for key, prefix in INDEX_FILE_PREFIXES.items()
}

# ISIN-keyed ESG disclosure scores, 0-100. Used for the "exclude by ESG score" criterion.
ESG_FILES = {
    key: PROCESSED_DIR / key / "esg.json" for key in INDEX_FILE_PREFIXES
}

# ---------------------------------------------------------------------------
# Index universe
# ---------------------------------------------------------------------------
# key -> display name. The dashboard lists an index once its files exist. To add
# another one, add its key here and to INDEX_FILE_PREFIXES.
DEMO_INDEX = "demo"  # simulated, see src/demo_data.py
AVAILABLE_INDEXES = {
    DEMO_INDEX: "Demo Index (simulated)",
    "sp500": "S&P 500",
    "nasdaq100": "Nasdaq 100",
    "dow30": "Dow Jones Industrial Average",
    "sptsx": "S&P/TSX Composite",
    "sptsx60": "S&P/TSX 60",
    "mxca": "MSCI Canada",
}

# ---------------------------------------------------------------------------
# Weighting methods
# ---------------------------------------------------------------------------
WEIGHTING_METHODS = {
    "market_cap": "Method 1 — Index-Weight Proportional",
    "equal": "Method 2 — Equal Weight",
    "sector_matched": "Method 3 — Match GICS Sector Weights",
    "industry_matched": "Method 4 — Match GICS Industry Group Weights",
    "risk_factor": "Method 5 — Risk Factor Hedging",
}

