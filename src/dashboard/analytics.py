"""
Standard risk/performance metrics computed from two aligned daily-return
series (portfolio and benchmark). Feeds Tab 1 (Historical Performance) and
Tab 2 (Risk & Performance Metrics).

All returns are decimals (0.01 = +1%), all "annualized" figures assume
252 trading days/year. rf (risk-free rate) defaults to 0 — plug in a real
risk-free series if you have one and want a proper Sharpe/alpha.
"""
from typing import Optional, Tuple

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def annualized_return(daily_returns: pd.Series) -> float:
    r = daily_returns.dropna()
    if r.empty:
        return np.nan
    cum = (1 + r).prod()
    return float(cum ** (TRADING_DAYS / len(r)) - 1)


def annualized_vol(daily_returns: pd.Series) -> float:
    r = daily_returns.dropna()
    return float(r.std() * np.sqrt(TRADING_DAYS)) if not r.empty else np.nan


def sharpe_ratio(daily_returns: pd.Series, rf_annual: float = 0.0) -> float:
    vol = annualized_vol(daily_returns)
    if not vol:
        return np.nan
    return (annualized_return(daily_returns) - rf_annual) / vol


def _aligned(port_r: pd.Series, bench_r: pd.Series) -> pd.DataFrame:
    return pd.concat([port_r, bench_r], axis=1, keys=["port", "bench"]).dropna()


def beta(port_r: pd.Series, bench_r: pd.Series) -> float:
    a = _aligned(port_r, bench_r)
    if len(a) < 2 or a["bench"].var() == 0:
        return np.nan
    return float(a["port"].cov(a["bench"]) / a["bench"].var())


def alpha(port_r: pd.Series, bench_r: pd.Series, rf_annual: float = 0.0) -> float:
    b = beta(port_r, bench_r)
    if np.isnan(b):
        return np.nan
    ar_p = annualized_return(port_r)
    ar_b = annualized_return(bench_r)
    return ar_p - (rf_annual + b * (ar_b - rf_annual))


def tracking_error(port_r: pd.Series, bench_r: pd.Series) -> float:
    a = _aligned(port_r, bench_r)
    if a.empty:
        return np.nan
    diff = a["port"] - a["bench"]
    return float(diff.std() * np.sqrt(TRADING_DAYS))


def information_ratio(port_r: pd.Series, bench_r: pd.Series) -> float:
    te = tracking_error(port_r, bench_r)
    if not te:
        return np.nan
    excess = annualized_return(port_r) - annualized_return(bench_r)
    return excess / te


def max_drawdown(level_series: pd.Series) -> Tuple[float, pd.Series]:
    """Returns (worst drawdown as a negative decimal, the full drawdown
    series) so the caller can both show the number and chart the series."""
    s = level_series.dropna()
    if s.empty:
        return np.nan, pd.Series(dtype=float)
    running_max = s.cummax()
    dd = s / running_max - 1
    return float(dd.min()), dd


def capture_ratios(port_r: pd.Series, bench_r: pd.Series) -> Tuple[float, float]:
    """(up_capture, down_capture) — portfolio's average return on the
    benchmark's up days / down days, relative to the benchmark's own
    average on those days. 1.0 = matched the benchmark exactly."""
    a = _aligned(port_r, bench_r)
    if a.empty:
        return np.nan, np.nan
    up = a[a["bench"] > 0]
    down = a[a["bench"] < 0]
    up_capture = float(up["port"].mean() / up["bench"].mean()) if len(up) and up["bench"].mean() else np.nan
    down_capture = float(down["port"].mean() / down["bench"].mean()) if len(down) and down["bench"].mean() else np.nan
    return up_capture, down_capture


def summary_table(port_r: pd.Series, bench_r: pd.Series, port_level: pd.Series) -> pd.DataFrame:
    """One-stop metrics table for Tab 2."""
    dd, _ = max_drawdown(port_level)
    up_cap, down_cap = capture_ratios(port_r, bench_r)
    rows = {
        "Beta (vs. benchmark)": beta(port_r, bench_r),
        "Alpha (annualized)": alpha(port_r, bench_r),
        "Tracking Error (annualized)": tracking_error(port_r, bench_r),
        "Information Ratio": information_ratio(port_r, bench_r),
        "Max Drawdown": dd,
        "Up-Capture": up_cap,
        "Down-Capture": down_cap,
    }
    return pd.DataFrame({"Value": rows})
