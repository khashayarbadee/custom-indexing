"""Factor-exposure calculations for the dashboard."""
from datetime import date
from typing import Optional

import pandas as pd

import index_engine
from optimizer import FACTOR_COLUMNS

TRADING_DAYS = 252


def _months_between(start: date, end: date):
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield y, m
        m += 1
        if m > 12:
            m, y = 1, y + 1


def _trailing_returns_matrix(index_key: str, as_of: date, months: int = 12) -> Optional[pd.DataFrame]:
    # `months` calendar months before as_of, clamped to day 1
    start_month = as_of.month - months
    start_year = as_of.year
    while start_month <= 0:
        start_month += 12
        start_year -= 1
    start = date(start_year, start_month, 1)

    frames = [
        index_engine._load_returns_month_cached(index_key, y, m)
        for y, m in _months_between(start, as_of)
    ]
    frames = [f for f in frames if f is not None]
    if not frames:
        return None
    combined = pd.concat(frames).sort_index()
    return combined[(combined.index.date >= start) & (combined.index.date <= as_of)]


def momentum_12m(index_key: str, as_of: date) -> pd.Series:
    """Per-ISIN trailing 12-month cumulative return (decimal)."""
    m = _trailing_returns_matrix(index_key, as_of)
    if m is None or m.empty:
        return pd.Series(dtype=float)
    return (1 + m / 100).prod() - 1


def realized_vol_12m(index_key: str, as_of: date) -> pd.Series:
    """Per-ISIN trailing 12-month annualized realized volatility (decimal)."""
    m = _trailing_returns_matrix(index_key, as_of)
    if m is None or m.empty:
        return pd.Series(dtype=float)
    return (m / 100).std() * (TRADING_DAYS ** 0.5)


def _portfolio_average(weights_df: pd.DataFrame, factor_series: pd.Series) -> Optional[float]:
    if weights_df.empty or factor_series.empty:
        return None
    w = weights_df.set_index("ISIN")["weight"]
    common = w.index.intersection(factor_series.dropna().index)
    if len(common) == 0:
        return None
    w2 = w.loc[common]
    w2 = w2 / w2.sum()
    return float((w2 * factor_series.loc[common]).sum())


def compute_return_based_exposures(
    index_key: str, as_of: date, custom_weights: pd.DataFrame, benchmark_weights: pd.DataFrame
) -> pd.DataFrame:
    """Return weighted-average trailing momentum and low volatility."""
    mom = momentum_12m(index_key, as_of)
    vol = realized_vol_12m(index_key, as_of)

    rows = []
    for label, series, sign in [("Momentum (12m)", mom, 1), ("Low Volatility", vol, -1)]:
        port_val = _portfolio_average(custom_weights, series)
        bench_val = _portfolio_average(benchmark_weights, series)
        rows.append(
            {
                "Factor": label,
                "Portfolio": None if port_val is None else sign * port_val,
                "Original Index": None if bench_val is None else sign * bench_val,
            }
        )
    return pd.DataFrame(rows).set_index("Factor")


def compute_factor_exposures(
    membership_df: pd.DataFrame,
    custom_weights: pd.DataFrame,
    benchmark_weights: pd.DataFrame,
) -> pd.DataFrame:
    """Return weighted-average factor scores from a snapshot.

    Missing scores are excluded factor by factor and the remaining portfolio
    weights are renormalized, matching the missing-data treatment used by the
    other dashboard exposure calculations.
    """
    if membership_df.empty or "ISIN" not in membership_df.columns:
        return pd.DataFrame(columns=["Portfolio", "Original Index"])

    members = membership_df.dropna(subset=["ISIN"]).drop_duplicates("ISIN")
    rows = []
    for factor in FACTOR_COLUMNS:
        if factor not in members.columns:
            continue
        scores = pd.to_numeric(members[factor], errors="coerce")
        factor_series = pd.Series(scores.to_numpy(), index=members["ISIN"])
        rows.append(
            {
                "Factor": factor,
                "Portfolio": _portfolio_average(custom_weights, factor_series),
                "Original Index": _portfolio_average(benchmark_weights, factor_series),
            }
        )

    if not rows:
        return pd.DataFrame(columns=["Portfolio", "Original Index"])
    return pd.DataFrame(rows).set_index("Factor")
