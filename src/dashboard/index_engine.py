"""
Turns (index, exclusions, weighting method, date range) into two daily
index series: your custom exclusion index, and the unmodified benchmark, so
they can be plotted side by side — plus the last day's full component
breakdown (weights, sector/industry group comparisons) for the analytics
dashboard.

Data expected on disk (see config.py for the paths):
- data/processed/<index>/members/<index>_memb_YYYY_MM_01.csv
    One file per MONTH (always the 1st): ticker, Price, Shares Outstanding,
    ISIN, Full Company Name, GICS Sector, Industry Group, Index Weight (%),
    plus factor columns (Quality, Value, Growth, Momentum, Size,
    Volatility, Dividend Yield, Beta, Liquidity, Profitability, Leverage).
- data/processed/<index>/returns/<YYYY-MM>/daily_returns_YYYY_MM.csv
    One file per month: first column is the date, remaining columns are
    ISINs, values are that day's return in percent (e.g. 1.19 = +1.19%)
- data/processed/<index>/<index>_{price,total}_ret_index_values.csv
    Official pre-computed index level (Date, Adj Close, ...) — used as
    the benchmark line.
- data/processed/<index>/esg.json
    ISIN-keyed ESG disclosure scores, for the ESG exclusion
    criterion. See storage.load_esg_scores().

REBALANCE CADENCE — important: the members files only exist monthly (the
1st of each month), not daily. This is a monthly-rebalanced index: weights
are computed once per month from that month's snapshot and held constant
for every trading day until the next snapshot, with daily returns applied
against those fixed weights in between. build_index_series() recomputes
weights only when it crosses into a month that has a new snapshot file;
otherwise it carries the last known weights forward.

Weighting methods:
- market_cap        Method 1 — proportional to the official index weight.
                     With no exclusions this reproduces the index itself,
                     including its free-float adjustments.
- equal             Method 2 — 1/N across whatever's left.
- sector_matched     Method 3 — redistributed so the resulting portfolio's
                     GICS Sector weights match the *original* index's
                     sector weights as closely as possible (renormalized
                     over sectors that still have surviving names); within
                     each sector, split by index weight.
- industry_matched   Method 4 — same idea, one level more granular
                     (Industry Group instead of Sector).
- risk_factor        Method 5 — Risk Factor Hedging. Delegates to
                     optimizer.solve_risk_factor_weights(), a convex QP
                     that jointly minimizes sector deviation, industry
                     deviation, and factor-exposure deviation from the
                     original index (see optimizer.py and
                     docs/optimizer_methodology.md for the derivation).

Simplifying assumptions worth knowing:
- On a given day, if a constituent has a weight but no return (or vice
  versa), it's dropped and the remaining weights are renormalized to 100%
  for that day only.
- The benchmark line comes from the official pre-computed index file,
  rebased to 100 at the first day in range. Falls back to reconstructing
  it from monthly weights x daily returns if no official file exists.
"""
import functools
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Optional

import pandas as pd

import config
import optimizer

if str(config.REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(config.REPO_ROOT))

from src.member_files import WEIGHT_COL, is_point_in_time, read_members_csv

WEIGHTS_COLUMNS = [
    "ticker", "ISIN", "Full Company Name", "GICS Sector", "Industry Group",
    "Price", "weight",
]


def _members_path(index_key: str, month_start: date) -> Optional[Path]:
    folder = config.MEMBERS_DIR.get(index_key)
    if folder is None:
        return None
    prefix = config.INDEX_FILE_PREFIXES.get(index_key, index_key)
    return folder / f"{prefix}_memb_{month_start:%Y_%m}_01.csv"


def load_membership_for_month(index_key: str, year: int, month: int) -> Optional[pd.DataFrame]:
    """Load the snapshot for a given month (files are always dated the 1st).
    Returns None if no file exists for that month (e.g. before the data
    starts, or a genuine gap)."""
    path = _members_path(index_key, date(year, month, 1))
    if path is None or not path.exists():
        return None
    df = read_members_csv(path)
    df["ticker"] = df["ticker"].astype(str).str.upper()
    return df


def load_membership_for_date(index_key: str, day: date) -> Optional[pd.DataFrame]:
    """Convenience wrapper: whatever day is passed, load that month's
    snapshot (there's only ever one per month)."""
    return load_membership_for_month(index_key, day.year, day.month)


def latest_membership_snapshot(index_key: str) -> Optional[pd.DataFrame]:
    """Most recent members file on disk for this index (by filename, which
    sorts chronologically since it's YYYY_MM_01). Used to populate the
    exclusion pickers (tickers/sectors/industry groups) with current data.
    Skips stray non-standard files (e.g. hand-edited scratch copies with
    "factors" in the name) that don't match the real naming pattern."""
    folder = config.MEMBERS_DIR.get(index_key)
    if folder is None or not Path(folder).exists():
        return None
    prefix = config.INDEX_FILE_PREFIXES.get(index_key, index_key)
    files = sorted(
        f for f in Path(folder).glob(f"{prefix}_memb_*.csv")
        if "factors" not in f.stem.lower()
    )
    if not files:
        return None
    df = read_members_csv(files[-1])
    df["ticker"] = df["ticker"].astype(str).str.upper()
    return df


@functools.lru_cache(maxsize=64)
def _load_returns_month_cached(index_key: str, year: int, month: int) -> Optional[pd.DataFrame]:
    folder = config.RETURNS_DIR.get(index_key)
    if folder is None:
        return None
    path = folder / f"{year}-{month:02d}" / f"daily_returns_{year}_{month:02d}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, index_col=0, parse_dates=True)


def available_dates(index_key: str) -> Optional[tuple[date, date]]:
    """Return the first and last day with stored returns, or None."""
    folder = config.RETURNS_DIR.get(index_key)
    files = sorted(Path(folder).glob("*/daily_returns_*.csv")) if folder else []
    if not files:
        return None
    first, last = (
        pd.read_csv(path, usecols=[0], index_col=0, parse_dates=True).index
        for path in (files[0], files[-1])
    )
    if first.empty or last.empty:
        return None
    return first.min().date(), last.max().date()


def load_return_row(index_key: str, day: date) -> Optional[pd.Series]:
    df = _load_returns_month_cached(index_key, day.year, day.month)
    if df is None:
        return None
    ts = pd.Timestamp(day)
    if ts not in df.index:
        return None
    return df.loc[ts]


def _match_group_weights(full_df: pd.DataFrame, included_df: pd.DataFrame, group_col: str) -> pd.Series:
    """Method 3/4 core: target = the *original* index's weight distribution
    across `group_col` (Sector or Industry Group), renormalized over
    whichever groups still have surviving members. Within each group,
    split proportional to index weight. Returns a weight Series aligned to
    included_df's index."""
    orig_group_weight = (
        full_df.dropna(subset=["Index Weight (%)"]).groupby(group_col)["Index Weight (%)"].sum()
    )
    total = orig_group_weight.sum()
    orig_group_weight = orig_group_weight / total if total > 0 else orig_group_weight

    avail_groups = included_df[group_col].dropna().unique()
    avail_target = orig_group_weight.reindex(avail_groups).fillna(0)
    avail_total = avail_target.sum()
    avail_target = avail_target / avail_total if avail_total > 0 else avail_target

    group_total = included_df.groupby(group_col)[WEIGHT_COL].transform("sum")
    target = included_df[group_col].map(avail_target)
    weight = target * (included_df[WEIGHT_COL] / group_total)
    return weight.fillna(0.0)


def compute_custom_weights(
    membership_df: pd.DataFrame,
    excluded_tickers: set,
    method: str,
    excluded_sectors: Optional[set] = None,
    excluded_industry_groups: Optional[set] = None,
    lambda_sector: float = optimizer.DEFAULT_LAMBDA_SECTOR,
    lambda_industry: float = optimizer.DEFAULT_LAMBDA_INDUSTRY,
    lambda_factor: float = optimizer.DEFAULT_LAMBDA_FACTOR,
) -> pd.DataFrame:
    """Drop excluded tickers/sectors/industry groups, then weight the rest
    by the chosen method, renormalized so weights sum to 100%. Keeps
    company name/sector/industry/price columns along for display.

    lambda_sector/industry/factor only apply to method="risk_factor"
    (Method 5) — see optimizer.py."""
    excluded_sectors = excluded_sectors or set()
    excluded_industry_groups = excluded_industry_groups or set()

    if method == "risk_factor":
        return optimizer.solve_risk_factor_weights(
            membership_df, excluded_tickers, excluded_sectors, excluded_industry_groups,
            lambda_sector=lambda_sector, lambda_industry=lambda_industry, lambda_factor=lambda_factor,
        )

    df = membership_df.copy()
    df = df.dropna(subset=[WEIGHT_COL, "ISIN"])

    excl_mask = df["ticker"].isin(excluded_tickers)
    if excluded_sectors:
        excl_mask |= df["GICS Sector"].isin(excluded_sectors)
    if excluded_industry_groups:
        excl_mask |= df["Industry Group"].isin(excluded_industry_groups)
    included = df[~excl_mask].copy()

    if method == "market_cap":
        total = included[WEIGHT_COL].sum()
        included["weight"] = included[WEIGHT_COL] / total if total > 0 else 0.0
    elif method == "equal":
        included["weight"] = 1.0 / len(included) if len(included) else 0.0
    elif method == "sector_matched":
        included["weight"] = _match_group_weights(df, included, "GICS Sector")
    elif method == "industry_matched":
        included["weight"] = _match_group_weights(df, included, "Industry Group")
    else:
        raise ValueError(f"Unknown weighting method: {method}")

    total = included["weight"].sum()
    if total > 0:
        included["weight"] = included["weight"] / total  # safety renormalize
    return included[WEIGHTS_COLUMNS].sort_values("weight", ascending=False).reset_index(drop=True)


def benchmark_weights(membership_df: pd.DataFrame) -> pd.DataFrame:
    """The index's own published weights, untouched, renormalized to sum to
    100%. Used both as the "original index" comparison point (sector
    tables, factor exposure) and as a fallback benchmark return source
    when no official index file is available."""
    df = membership_df.dropna(subset=["Index Weight (%)", "ISIN"]).copy()
    total = df["Index Weight (%)"].sum()
    df["weight"] = df["Index Weight (%)"] / total if total > 0 else 0.0
    keep = ["ticker", "ISIN", "GICS Sector", "Industry Group", "weight"]
    return df[[c for c in keep if c in df.columns]]


@functools.lru_cache(maxsize=8)
def load_official_index_series(index_key: str, series: str) -> Optional[pd.DataFrame]:
    """series is 'total_return' or 'price_return'. Returns a DataFrame
    indexed by date with an 'Adj Close' column, or None if not wired up
    for this index (see config.OFFICIAL_INDEX_FILES)."""
    paths = config.OFFICIAL_INDEX_FILES.get(index_key, {})
    path = paths.get(series)
    if path is None or not Path(path).exists():
        return None
    df = pd.read_csv(path, parse_dates=["Date"])
    return df.set_index("Date").sort_index()


# Below this share of index weight, a day's returns are not representative.
MIN_DAILY_COVERAGE = 0.5
# A month is flagged when less than this share of index weight has returns.
MIN_MONTHLY_COVERAGE = 0.95


def _returns_coverage(index_key: str, year: int, month: int, weights: pd.DataFrame) -> float:
    """Return the share of index weight that has returns in the month."""
    returns = _load_returns_month_cached(index_key, year, month)
    if returns is None or weights.empty:
        return 0.0
    covered = returns.columns[returns.notna().any()]
    return float(weights.loc[weights["ISIN"].isin(covered), "weight"].sum())


def _weighted_return(weights_df: pd.DataFrame, returns_row: Optional[pd.Series]) -> Optional[float]:
    """Weighted average daily return as a decimal (0.012 = +1.2%), matched
    by ISIN and renormalized over whichever names have both a weight and a
    return that day."""
    if returns_row is None or weights_df.empty:
        return None
    weights = weights_df.set_index("ISIN")["weight"]
    common = weights.index.intersection(returns_row.dropna().index)
    # On a market holiday a company listed abroad can still have a return.
    if weights.loc[common].sum() < MIN_DAILY_COVERAGE * weights.sum():
        return None
    w = weights.loc[common]
    w = w / w.sum()
    r = returns_row.loc[common] / 100.0
    return float((w * r).sum())


@dataclass
class IndexResult:
    series: pd.DataFrame                 # daily custom_index / benchmark_index / returns / n_constituents
    last_day: Optional[date]             # the last day actually computed
    last_day_weights: pd.DataFrame       # that day's custom index components + weights
    last_day_membership: pd.DataFrame = field(default_factory=pd.DataFrame)  # full snapshot, for sector/industry & original-weight comparisons
    biased_months: int = 0               # months with undated weights or too few returns


def build_index_series(
    index_key: str,
    start: date,
    end: date,
    excluded_tickers: list,
    method: str,
    excluded_sectors: Optional[list] = None,
    excluded_industry_groups: Optional[list] = None,
    benchmark_series: str = "total_return",
    lambda_sector: float = optimizer.DEFAULT_LAMBDA_SECTOR,
    lambda_industry: float = optimizer.DEFAULT_LAMBDA_INDUSTRY,
    lambda_factor: float = optimizer.DEFAULT_LAMBDA_FACTOR,
) -> IndexResult:
    """Day-by-day custom vs. benchmark index levels, both rebased to 100 at
    the first available trading day in [start, end], plus the last day's
    full breakdown for the analytics dashboard.

    Weights are recomputed only when a trading day crosses into a month
    that has its own snapshot file (see module docstring — this is a
    monthly-rebalanced index, not a daily one, because that's the actual
    cadence of the data). Between snapshots, the last computed weights are
    carried forward and applied to each day's return.

    benchmark_series: 'total_return' (default) or 'price_return' — which
    official index file to use for the benchmark line. Falls back to
    reconstructing the benchmark from monthly weights x daily returns if
    no official file is found for this index.

    lambda_sector/industry/factor: only used when method="risk_factor"."""
    excluded_set = {t.upper() for t in excluded_tickers}
    excluded_sector_set = set(excluded_sectors or [])
    excluded_industry_set = set(excluded_industry_groups or [])

    custom_level, bench_level = 100.0, 100.0
    official_df = load_official_index_series(index_key, benchmark_series)
    official_base = None  # official level on the first day we actually find one, for rebasing
    rows = []
    last_day: Optional[date] = None

    biased_months = 0

    current_month = None          # (year, month) of the snapshot currently in effect
    current_membership = pd.DataFrame()
    current_custom_w = pd.DataFrame()
    current_bench_w = pd.DataFrame()

    for ts in pd.bdate_range(start, end):
        d = ts.date()
        this_month = (d.year, d.month)

        if this_month != current_month:
            # Crossing into a new month — reload the snapshot if one exists
            # for it; if not, keep using whatever we already have (carry
            # forward) so a single missing monthly file doesn't blank out
            # the rest of the range.
            new_membership = load_membership_for_month(index_key, d.year, d.month)
            if new_membership is not None:
                current_membership = new_membership
                current_custom_w = compute_custom_weights(
                    current_membership, excluded_set, method,
                    excluded_sector_set, excluded_industry_set,
                    lambda_sector=lambda_sector, lambda_industry=lambda_industry, lambda_factor=lambda_factor,
                )
                current_bench_w = benchmark_weights(current_membership)
                coverage = _returns_coverage(index_key, d.year, d.month, current_bench_w)
                biased_months += (
                    not is_point_in_time(new_membership) or coverage < MIN_MONTHLY_COVERAGE
                )
            current_month = this_month

        if current_membership.empty:
            continue  # no snapshot available yet at all (before data starts)

        returns_row = load_return_row(index_key, d)

        # Both lines start at 100 on the first day, so that day's return is
        # left out of both.
        custom_ret = _weighted_return(current_custom_w, returns_row) if rows else None
        if custom_ret is not None:
            custom_level *= 1 + custom_ret

        if official_df is not None:
            if ts in official_df.index:
                raw_level = float(official_df.loc[ts, "Adj Close"])
                if official_base is None:
                    official_base = raw_level
                bench_level = 100.0 * raw_level / official_base
            # else: no official value this exact day — carry the last
            # known bench_level forward rather than guessing.
        else:
            bench_ret = _weighted_return(current_bench_w, returns_row) if rows else None
            if bench_ret is not None:
                bench_level *= 1 + bench_ret

        rows.append(
            {
                "date": d,
                "custom_index": custom_level,
                "benchmark_index": bench_level,
                "custom_return": custom_ret,
                "n_constituents": len(current_custom_w),
            }
        )
        last_day = d

    series = pd.DataFrame(rows)
    if not series.empty:
        series = series.set_index("date")
        series["benchmark_return"] = series["benchmark_index"].pct_change()

    return IndexResult(
        series=series,
        last_day=last_day,
        last_day_weights=current_custom_w,
        last_day_membership=current_membership,
        biased_months=biased_months,
    )


def group_weight_comparison(
    last_day_membership: pd.DataFrame, last_day_weights: pd.DataFrame, group_col: str
) -> pd.DataFrame:
    """Original index vs. optimized-portfolio weights aggregated by Sector
    or Industry Group, with the delta — for Tab 3."""
    if last_day_membership.empty or last_day_weights.empty:
        return pd.DataFrame(columns=["Original %", "Optimized %", "Delta (pp)"])

    orig = last_day_membership.dropna(subset=["Index Weight (%)"]).groupby(group_col)["Index Weight (%)"].sum()
    orig = orig / orig.sum() * 100 if orig.sum() > 0 else orig

    cust = last_day_weights.groupby(group_col)["weight"].sum() * 100

    out = pd.DataFrame({"Original %": orig, "Optimized %": cust}).fillna(0.0)
    out["Delta (pp)"] = out["Optimized %"] - out["Original %"]
    return out.sort_values("Original %", ascending=False)
