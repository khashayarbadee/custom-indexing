"""
Helpers for the exclusion pickers and the downloadable configuration file.
"""
import functools
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

import config
import index_engine


def build_payload(
    username: str,
    index_key: str,
    excluded_stocks: list[str],
    weighting_method_key: str,
    start_date=None,
    end_date=None,
    excluded_sectors: list[str] = None,
    excluded_industry_groups: list[str] = None,
) -> dict:
    return {
        "username": username,
        "index": index_key,
        "excluded_stocks": sorted(excluded_stocks),
        "excluded_sectors": sorted(excluded_sectors or []),
        "excluded_industry_groups": sorted(excluded_industry_groups or []),
        "weighting_method": weighting_method_key,
        "start_date": start_date.isoformat() if start_date else None,
        "end_date": end_date.isoformat() if end_date else None,
        "last_updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def get_ticker_universe(index_key: str) -> list[str]:
    """
    Return the list of tickers available for the 'excluded stocks' box,
    based on the selected index, from the latest daily members file
    (has company name/sector too, and matches what index_engine actually
    uses).
    """
    memb = index_engine.latest_membership_snapshot(index_key)
    if memb is not None:
        return sorted(memb["ticker"].dropna().unique().tolist())
    return []


def get_ticker_company_names(index_key: str) -> dict[str, str]:
    """Return ``{ticker: full company name}`` for the latest snapshot.

    The ticker remains the actual multiselect value; this mapping is only
    used to present more informative labels in the dashboard.
    """
    memb = index_engine.latest_membership_snapshot(index_key)
    if memb is None or "Full Company Name" not in memb.columns:
        return {}

    names = memb.dropna(subset=["ticker", "Full Company Name"])
    return {
        str(row["ticker"]).strip().upper(): str(row["Full Company Name"]).strip()
        for _, row in names.iterrows()
        if str(row["Full Company Name"]).strip()
    }


def get_sector_list(index_key: str) -> list[str]:
    """GICS Sectors available for the 'exclude by sector' picker."""
    memb = index_engine.latest_membership_snapshot(index_key)
    if memb is None or "GICS Sector" not in memb.columns:
        return []
    return sorted(memb["GICS Sector"].dropna().unique().tolist())


def get_industry_group_list(index_key: str) -> list[str]:
    """Industry Groups available for the 'exclude by industry' picker."""
    memb = index_engine.latest_membership_snapshot(index_key)
    if memb is None or "Industry Group" not in memb.columns:
        return []
    return sorted(memb["Industry Group"].dropna().unique().tolist())


def parse_uploaded_ticker_csv(uploaded_file) -> list[str]:
    """Parse a user-uploaded exclusions CSV into a flat ticker list.
    Accepts either a column literally named 'ticker'/'tickers'/'symbol',
    or — if there's no header match — just takes the first column."""
    try:
        df = pd.read_csv(uploaded_file)
    except Exception:
        return []
    if df.empty:
        return []
    col = next(
        (c for c in df.columns if str(c).strip().lower() in ("ticker", "tickers", "symbol", "symbols")),
        df.columns[0],
    )
    return sorted({str(t).strip().upper() for t in df[col].dropna() if str(t).strip()})


@functools.lru_cache(maxsize=4)
def load_esg_scores(index_key: str) -> Optional[pd.DataFrame]:
    """ESG disclosure scores as a DataFrame with the columns ISIN, ticker,
    esg_score, environmental_score, social_score and governance_score, or
    None if the index has no score file."""
    path = config.ESG_FILES.get(index_key)
    if path is None or not Path(path).exists():
        return None
    with open(path) as f:
        raw = json.load(f)
    df = pd.DataFrame.from_dict(raw, orient="index")
    df.index.name = "ISIN"
    return df.reset_index()


def tickers_below_esg_threshold(index_key: str, min_score: float, score_field: str = "esg_score") -> list[str]:
    """Tickers whose ESG score is below min_score (or missing entirely —
    treated conservatively as failing the bar, since 'unknown' shouldn't
    silently pass a minimum-disclosure filter)."""
    esg = load_esg_scores(index_key)
    if esg is None:
        return []
    universe = latest_membership_snapshot_tickers(index_key)
    below = esg[esg[score_field].isna() | (esg[score_field] < min_score)]
    tickers = set(below["ticker"].dropna().str.upper())
    return sorted(tickers & universe) if universe else sorted(tickers)


def latest_membership_snapshot_tickers(index_key: str) -> set:
    memb = index_engine.latest_membership_snapshot(index_key)
    return set(memb["ticker"].dropna().str.upper()) if memb is not None else set()
