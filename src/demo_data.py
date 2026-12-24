"""
Simulated demo index.

Builds ``data/processed/demo`` so the dashboard can be tried without
market data. Every company, price, return and score is generated from random
numbers and the assumptions below. No market data file is read, and the
companies do not exist: tickers end in ``.SIM`` and ISINs start with ``ZZ``,
a code never assigned to a country.

The files use the layout in ``docs/data_format.md``, so the dashboard treats
them like any other index. The same seed always gives the same files::

    python -m src.demo_data
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr,
    USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday, sunday_to_monday,
)

from src.member_files import (
    FACTOR_COLUMNS, MEMBER_COLUMNS, SOURCE_COL, SOURCE_DRIFTED, SOURCE_OFFICIAL, WEIGHT_COL,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

DEMO_KEY = "demo"
DEMO_START = date(2024, 1, 1)
DEMO_END = date(2026, 12, 22)
SEED = 21

N_MEMBERS = 100
N_COMPANIES = 124  # the extra companies join as others leave
WARM_UP_DAYS = 260  # history before DEMO_START, used by the trailing scores
DAYS = 252
ANCHOR_MONTHS = (1, 4, 7, 10)

# Assumptions, not estimates from any data set.
# sector: (companies, size tilt, market beta, sector volatility, cyclical tilt,
#          dividend yield, industry groups)
SECTORS: dict[str, tuple[int, float, float, float, float, float, tuple[str, ...]]] = {
    "Information Technology": (20, 0.75, 1.22, 0.085, -0.03, 0.007,
                               ("Software", "Semiconductors", "IT Services")),
    "Financials": (17, 0.10, 1.02, 0.080, 0.07, 0.024,
                   ("Banks", "Insurance", "Capital Markets")),
    "Health Care": (15, 0.10, 0.72, 0.080, -0.05, 0.015,
                    ("Pharmaceuticals", "Biotechnology", "Health Care Equipment")),
    "Consumer Discretionary": (13, 0.20, 1.18, 0.080, 0.04, 0.010,
                               ("Specialty Retail", "Hotels, Restaurants & Leisure", "Automobiles")),
    "Industrials": (15, -0.10, 1.03, 0.060, 0.07, 0.016,
                    ("Machinery", "Aerospace & Defense", "Ground Transportation")),
    "Communication Services": (7, 0.45, 1.02, 0.090, -0.01, 0.010,
                               ("Interactive Media & Services", "Entertainment", "Media")),
    "Consumer Staples": (10, 0.00, 0.55, 0.065, -0.06, 0.028,
                         ("Food Products", "Beverages", "Household Products")),
    "Energy": (8, -0.05, 0.95, 0.170, 0.11, 0.036,
               ("Oil, Gas & Consumable Fuels", "Energy Equipment & Services")),
    "Utilities": (7, -0.35, 0.50, 0.100, -0.08, 0.034,
                  ("Electric Utilities", "Multi-Utilities")),
    "Real Estate": (6, -0.35, 0.88, 0.100, -0.03, 0.036,
                    ("Specialized REITs", "Residential REITs")),
    "Materials": (6, -0.35, 1.03, 0.080, 0.09, 0.019,
                  ("Chemicals", "Metals & Mining")),
}

_STARTS = ("Al", "Bre", "Cor", "Dal", "Er", "Fen", "Gal", "Hal", "Ith", "Jor", "Kel", "Lor",
           "Mar", "Nor", "Or", "Pel", "Quil", "Ras", "Sel", "Tor", "Ul", "Var", "Wen", "Yar", "Zel")
_MIDDLES = ("da", "ve", "mi", "ro", "ne", "tho")
_ENDINGS = ("wyn", "mont", "dane", "ric", "vane", "thos", "lund", "bry", "quist", "mere")
# One word per industry group, in the same order as in SECTORS.
_WORDS = {
    "Information Technology": ("Software", "Devices", "Systems"),
    "Financials": ("Bancorp", "Assurance", "Financial"),
    "Health Care": ("Therapeutics", "Biosciences", "Medical"),
    "Consumer Discretionary": ("Retail", "Resorts", "Motors"),
    "Industrials": ("Engineering", "Aerospace", "Logistics"),
    "Communication Services": ("Interactive", "Studios", "Media"),
    "Consumer Staples": ("Foods", "Beverages", "Household"),
    "Energy": ("Petroleum", "Drilling"),
    "Utilities": ("Electric", "Utilities"),
    "Real Estate": ("Properties", "Residential"),
    "Materials": ("Chemicals", "Mining"),
}

ESG_FIELDS = (
    "esg_score", "environmental_score", "social_score", "governance_score",
)


class _TradingHolidays(AbstractHolidayCalendar):
    rules = [
        Holiday("New Year", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


def _isin(number: int) -> str:
    """Return a well-formed ISIN under the unassigned country code ZZ."""
    body = f"ZZ{number:09d}"
    digits = "".join(str(int(c, 36)) for c in body)
    total = 0
    for i, digit in enumerate(reversed(digits)):
        value = int(digit) * (2 if i % 2 == 0 else 1)
        total += value // 10 + value % 10
    return f"{body}{-total % 10}"


def _shocks(rng: np.random.Generator, size, df: int) -> np.ndarray:
    """Fat-tailed shocks with unit variance."""
    return rng.standard_t(df, size) * np.sqrt((df - 2) / df)


def _zscore(values: np.ndarray) -> np.ndarray:
    return np.clip((values - np.mean(values)) / np.std(values), -3, 3)


def _companies(rng: np.random.Generator) -> pd.DataFrame:
    """Draw the fictitious companies and their fixed characteristics."""
    stems = [a + b + c for a in _STARTS for b in _MIDDLES for c in _ENDINGS]
    stems = [str(s) for s in rng.permutation(stems)]
    rows, tickers = [], set()
    for sector, (count, size, beta, _, _, dividend, industries) in SECTORS.items():
        for i in range(count):
            while True:
                stem = stems.pop()
                ticker = f"{(stem[0] + stem[2:]).upper()[:4]}.SIM"
                if ticker not in tickers:
                    break
            tickers.add(ticker)
            rows.append({
                "ticker": ticker,
                "Full Company Name": f"{stem} {_WORDS[sector][i % len(industries)]}",
                "GICS Sector": sector,
                "Industry Group": industries[i % len(industries)],
                "log_cap": np.log(40e9) + size + 1.0 * rng.standard_normal(),
                "beta": max(0.2, beta + 0.17 * rng.standard_normal()),
                "dividend": max(0.0, dividend * rng.normal(1, 0.4)) * (rng.random() > 0.15),
            })
    frame = pd.DataFrame(rows)
    frame["ISIN"] = [_isin(int(n)) for n in rng.choice(10**9, len(frame), replace=False)]
    size_rank = _zscore(frame["log_cap"].to_numpy())
    frame["idio_vol"] = np.clip(0.215 - 0.025 * size_rank + 0.045 * rng.standard_normal(len(frame)),
                                0.12, 0.42)
    return frame


def _market_returns(rng: np.random.Generator, n_days: int) -> np.ndarray:
    """Market returns whose volatility clusters, as in real markets (GARCH)."""
    long_run = 0.145**2 / DAYS
    persistence, reaction = 0.90, 0.08
    shocks = _shocks(rng, n_days, 6)
    out, variance = np.empty(n_days), long_run
    for t in range(n_days):
        out[t] = np.sqrt(variance) * shocks[t]
        # Falls raise volatility more than rises do.
        surprise = out[t] ** 2 * (1.5 if out[t] < 0 else 0.5)
        variance = (1 - persistence - reaction) * long_run + persistence * variance + reaction * surprise
    return 0.095 / DAYS + out


def _simulate_returns(rng: np.random.Generator, companies: pd.DataFrame, n_days: int) -> np.ndarray:
    """Daily total returns (days x companies): market, sector, industry and own moves."""
    n = len(companies)
    market = _market_returns(rng, n_days)
    rotation = _shocks(rng, n_days, 6) / np.sqrt(DAYS)  # cyclical against defensive
    returns = market[:, None] * companies["beta"].to_numpy()

    for sector, (_, _, _, sector_vol, tilt, _, industries) in SECTORS.items():
        rows = np.flatnonzero(companies["GICS Sector"].eq(sector))
        common = sector_vol * _shocks(rng, n_days, 6) / np.sqrt(DAYS) + tilt * rotation
        returns[:, rows] += common[:, None]
        for industry in industries:
            group = np.flatnonzero(companies["Industry Group"].eq(industry))
            returns[:, group] += (0.06 * _shocks(rng, n_days, 6) / np.sqrt(DAYS))[:, None]

    own = companies["idio_vol"].to_numpy() / np.sqrt(DAYS)
    returns += own * _shocks(rng, (n_days, n), 5)
    # One larger move per quarter, as on an earnings day.
    for start in range(0, n_days, 63):
        days = start + rng.integers(0, 63, n)
        keep = np.flatnonzero(days < n_days)
        returns[days[keep], keep] += (own * 3.0 * rng.standard_normal(n))[keep]
    return np.clip(returns, -0.45, 0.45)


def _factor_scores(
    rng: np.random.Generator, companies: pd.DataFrame, past: np.ndarray, caps: np.ndarray,
    traits: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Factor scores. Those that can be measured use the simulated history."""
    market = past @ (caps / caps.sum())
    beta = np.array([np.cov(column, market)[0, 1] for column in past.T]) / market.var(ddof=1)
    noisy = {name: _zscore(value + 0.10 * rng.standard_normal(len(value)))
             for name, value in traits.items()}
    return pd.DataFrame({
        "Quality": noisy["Quality"],
        "Value": noisy["Value"],
        "Growth": noisy["Growth"],
        "Momentum": _zscore(np.log1p(past[:-21]).sum(axis=0)),
        "Size": _zscore(np.log(caps)),
        "Volatility": _zscore(past.std(axis=0)),
        "Dividend Yield": _zscore(companies["dividend"].to_numpy()),
        "Beta": _zscore(beta),
        "Liquidity": noisy["Liquidity"],
        "Profitability": noisy["Profitability"],
        "Leverage": noisy["Leverage"],
    }).round(4)


def _fixed_traits(rng: np.random.Generator, companies: pd.DataFrame) -> dict[str, np.ndarray]:
    """Slow-moving company traits with plausible links between them."""
    n = len(companies)
    noise = {k: rng.standard_normal(n) for k in ("q", "v", "g", "l", "p", "d")}
    sector = companies["GICS Sector"]
    growth_tilt = sector.map({
        "Information Technology": 0.9, "Communication Services": 0.5,
        "Consumer Discretionary": 0.3, "Health Care": 0.2, "Utilities": -0.9,
        "Energy": -0.5, "Financials": -0.5,
    }).fillna(-0.2).to_numpy()
    debt_tilt = sector.map({
        "Utilities": 1.0, "Real Estate": 0.9, "Information Technology": -0.6, "Health Care": -0.3,
    }).fillna(0.0).to_numpy()
    quality = noise["q"] + 0.3 * growth_tilt
    return {
        "Quality": quality,
        "Growth": growth_tilt + 0.8 * noise["g"],
        "Value": -0.8 * growth_tilt + 0.8 * noise["v"],
        "Liquidity": 0.7 * _zscore(companies["log_cap"].to_numpy()) + 0.6 * noise["l"],
        "Profitability": 0.65 * quality + 0.75 * noise["p"],
        "Leverage": debt_tilt - 0.35 * quality + 0.7 * noise["d"],
    }


def _esg_scores(rng: np.random.Generator, companies: pd.DataFrame) -> dict[str, dict]:
    """Disclosure scores. Larger companies disclose more, and a few have none."""
    size = _zscore(companies["log_cap"].to_numpy())
    result = {}
    for i, row in companies.iterrows():
        base = 48 + 7 * size[i] + 9 * rng.standard_normal()
        parts = np.clip([base - 8 + 8 * rng.standard_normal(), base - 6 + 7 * rng.standard_normal(),
                         base + 24 + 5 * rng.standard_normal()], 1, 98)
        scores = [round(float(v), 2) for v in (parts.mean(), *parts)]
        if rng.random() < 0.04:
            scores = [None] * 4
        result[row["ISIN"]] = {"ticker": row["ticker"], **dict(zip(ESG_FIELDS, scores))}
    return dict(sorted(result.items()))


def _write_csv(frame: pd.DataFrame, path: Path, **kwargs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, lineterminator="\n", **kwargs)


def generate(processed_dir: Path = PROCESSED_DIR, seed: int = SEED) -> Path:
    """Write the demo index under *processed_dir* and return its folder."""
    rng = np.random.default_rng(seed)
    holidays = _TradingHolidays().holidays(DEMO_START, DEMO_END)
    live = pd.bdate_range(DEMO_START, DEMO_END).difference(holidays)
    companies = _companies(rng)
    traits = _fixed_traits(rng, companies)
    returns = _simulate_returns(rng, companies, WARM_UP_DAYS + len(live))
    dividend = companies["dividend"].to_numpy() / DAYS

    # Company value and price at the close before each simulated day.
    growth = np.cumprod(1 + returns - dividend, axis=0)
    growth = np.vstack([np.ones(len(companies)), growth])
    cap = np.exp(companies["log_cap"].to_numpy()) * growth
    first_price = np.exp(rng.normal(np.log(110), 0.55, len(companies)))
    price = first_price * growth
    shares = np.round(np.exp(companies["log_cap"].to_numpy()) / first_price, -5)

    folder = Path(processed_dir) / DEMO_KEY
    members = np.sort(np.argsort(-cap[WARM_UP_DAYS])[:N_MEMBERS])
    price_level, total_level = 1000.0, 1000.0
    levels = []
    weights = np.zeros(len(companies))

    for month in live.to_period("M").unique():
        offsets = np.flatnonzero(live.to_period("M") == month)
        day0 = WARM_UP_DAYS + offsets[0]
        official = month.month in ANCHOR_MONTHS
        if official:
            if levels:
                # The smallest members make way for the largest outsiders.
                outside = np.setdiff1d(np.arange(len(companies)), members)
                changes = int(rng.integers(1, 4))
                leaving = members[np.argsort(cap[day0, members])[:changes]]
                joining = outside[np.argsort(-cap[day0, outside])[:changes]]
                members = np.sort(np.concatenate([np.setdiff1d(members, leaving), joining]))
            weights = np.zeros(len(companies))
            weights[members] = cap[day0, members] / cap[day0, members].sum()
        month_weights = weights.copy()

        for offset in offsets:
            day = WARM_UP_DAYS + offset
            total = float(weights @ returns[day])
            income = float(weights @ dividend)
            total_level *= 1 + total
            price_level *= 1 + total - income
            levels.append((live[offset], price_level, total_level))
            weights = weights * (1 + returns[day])
            weights /= weights.sum()

        scores = _factor_scores(
            rng, companies, returns[day0 - WARM_UP_DAYS:day0], cap[day0], traits,
        )
        # A few newer companies are not covered by the scores.
        scores.loc[companies.index % 31 == 7, FACTOR_COLUMNS] = np.nan

        snapshot = pd.concat([companies, scores], axis=1).iloc[members].copy()
        snapshot["date"] = month.start_time.date().isoformat()
        snapshot["Price"] = price[day0, members].round(2)
        snapshot["Shares Outstanding"] = shares[members].astype("int64")
        snapshot[WEIGHT_COL] = (100 * month_weights[members]).round(6)
        snapshot[SOURCE_COL] = SOURCE_OFFICIAL if official else SOURCE_DRIFTED
        snapshot = snapshot.sort_values(WEIGHT_COL, ascending=False)
        name = f"{DEMO_KEY}_memb_{month.year}_{month.month:02d}_01.csv"
        _write_csv(snapshot[MEMBER_COLUMNS], folder / "members" / name, index=False)

        daily = pd.DataFrame(
            100 * returns[WARM_UP_DAYS + offsets][:, members],
            index=pd.Index(live[offsets].strftime("%Y-%m-%d"), name="date"),
            columns=companies["ISIN"].iloc[members],
        ).round(4)
        name = f"daily_returns_{month.year}_{month.month:02d}.csv"
        _write_csv(daily.sort_index(axis=1), folder / "returns" / str(month) / name)

    table = pd.DataFrame(levels, columns=["Date", "price_ret", "total_ret"])
    table["Date"] = table["Date"].dt.strftime("%Y-%m-%d")
    for column in ("price_ret", "total_ret"):
        out = pd.DataFrame({"Date": table["Date"], "Adj Close": table[column].round(4)})
        out["Close"] = out["Adj Close"]
        out = out.reindex(columns=["Date", "Adj Close", "Close", "High", "Low", "Open", "Volume"])
        _write_csv(out, folder / f"{DEMO_KEY}_{column}_index_values.csv", index=False)

    ever = companies[companies["ISIN"].isin(_members_seen(folder))]
    text = json.dumps(_esg_scores(rng, ever.reset_index(drop=True)), indent=1)
    (folder / "esg.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    (folder / "README.txt").write_text(
        "SIMULATED DATA\n\nEvery company, price, return, weight and score in this folder is made up.\n"
        "Nothing here is market data. Created by src/demo_data.py.\n",
        encoding="utf-8", newline="\n",
    )
    return folder


def _members_seen(folder: Path) -> set[str]:
    """ISINs of every company that was a member at some point."""
    files = (folder / "members").glob("*.csv")
    return {isin for path in files for isin in pd.read_csv(path, usecols=["ISIN"])["ISIN"]}


if __name__ == "__main__":
    print(f"Simulated demo data written to {generate()}")
