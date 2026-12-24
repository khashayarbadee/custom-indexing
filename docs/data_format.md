# Data format

The dashboard reads one folder per index, `data/processed/<index>/`. The demo in `data/processed/demo/` is a complete example.

| File | Content | Needed |
|---|---|---|
| `members/<index>_memb_YYYY_MM_01.csv` | Members and weights at the start of a month | Yes |
| `returns/YYYY-MM/daily_returns_YYYY_MM.csv` | Daily returns of each company | Yes |
| `<index>_total_ret_index_values.csv` | Official index level, used as the benchmark | No |
| `esg.json` | ESG scores | No |

The names `sp500`, `nasdaq100`, `dow30`, `sptsx`, `sptsx60` and `mxca` are already set up, and appear in the dashboard once their folder exists. For another index, add its name to `INDEX_FILE_PREFIXES` and `AVAILABLE_INDEXES` in `src/dashboard/config.py`.

## Members

One row per company.

| Column | Content |
|---|---|
| `ticker`, `Full Company Name` | Shown in the dashboard |
| `ISIN` | Links the company to its returns and scores |
| `GICS Sector`, `Industry Group` | Used by the exclusions and by methods 3 to 5 |
| `Price` | Shown in the dashboard. The column is required but can be empty |
| `Index Weight (%)` | Weight in the index, in percent |
| `Weight Source` | `official` if the index provider published the weight for that date, `drifted` if it was carried forward with daily returns. Optional, but the dashboard warns when it is missing |
| `Quality`, `Value`, `Growth`, `Momentum`, `Size`, `Volatility`, `Dividend Yield`, `Beta`, `Liquidity`, `Profitability`, `Leverage` | Factor scores, as z-scores. Needed only for method 5, the optimizer |

Use the members and weights at the last close before the month starts. Using today's members for past months would leave out companies that have since been removed, and make the backtest look better than it was.

## Returns

The first column is the date, as `YYYY-MM-DD`. Every other column is an ISIN, and its values are total returns for the day in percent: `1.19` means +1.19%.

The dashboard warns when a month's returns cover less than 95% of the index weight. A day that covers less than half is skipped, because it is usually a market holiday.

## Index level

The dashboard reads the columns `Date` and `Adj Close`. Without this file, it calculates the benchmark from the member weights and daily returns.

## ESG scores

One entry per ISIN, with scores from 0 to 100. The exclusion uses `esg_score`. A company without a score is treated as below the minimum.

```json
{
  "ZZ0000000000": {
    "ticker": "ABC.SIM",
    "esg_score": 48.5,
    "environmental_score": 40.2,
    "social_score": 41.7,
    "governance_score": 63.6
  }
}
```

The scores have no date, so an ESG filter applies the same scores to every month of a backtest.
