# Custom Indexing

Build a version of a stock index without the companies you want to leave out, use an optimizer to keep it close to the original, and test how it would have performed.

Pick an index, exclude companies, sectors, industry groups or low ESG scores, choose how to reweight what is left, and compare the result with the benchmark on return, risk and factor exposure. A simulated demo index is included, so everything can be tried without a data subscription.

![Dashboard with the Energy sector excluded and the optimizer selected](docs/images/dashboard.jpg)

> **The included data is simulated.** Every company, price, return and score in the demo index is made up. It is not market data, and results from it say nothing about real investments.

## The optimizer

Leaving companies out of an index also shifts what the rest is exposed to. Without Energy, for example, the portfolio may also hold less value and more growth than the index. The optimizer chooses new weights that bring sector, industry and factor exposure back as close to the index as possible, by solving one convex problem:

$$\min_x \;\; \lambda_s \tfrac{1}{2}\lVert P^\top x - y\rVert_1 \;+\; \lambda_I \tfrac{1}{2}\lVert Q^\top x - z\rVert_1 \;+\; \lambda_f \lVert F_C^\top x_C - f_C\rVert_2^2$$

$$\text{subject to} \quad \sum_i x_i = 1, \quad x \ge 0, \quad x_i = 0 \text{ for excluded companies}$$

| Term | Keeps close to the index | Default weight |
|---|---|---|
| $\lambda_s$ | Sector weights | 0.25 |
| $\lambda_I$ | Industry group weights | 0.25 |
| $\lambda_f$ | Exposure to 11 factors, such as value, quality, momentum and size | 0.50 |

- **It finds the best answer, not just a good one.** The problem is convex, so any solution is a global optimum. It is solved with [CVXPY](https://www.cvxpy.org/).
- **Missing factor scores are handled without guessing.** Those companies still count towards the sector and industry terms, and are left out of the factor term.
- **The trade-off is yours.** The three weights can be changed in the dashboard.

It targets exposures, not tracking error, so compare both in the dashboard. The full derivation is in [docs/optimizer_methodology.md](docs/optimizer_methodology.md), and the code is in [src/dashboard/optimizer.py](src/dashboard/optimizer.py).

## Other features

- **Exclusions** by company, GICS sector, industry group, ESG disclosure score or an uploaded list.
- **Four simpler weighting methods** to compare with the optimizer: index weight, equal weight, sector-matched and industry-matched.
- **Point-in-time backtest**: each month uses the members and weights known at the time, which reduces look-ahead and survivorship bias. ESG scores have no history, so an ESG filter applies one set of scores to every date.
- **Analytics**: return, volatility, Sharpe ratio, beta, tracking error, drawdown, capture ratios, and sector, industry and factor comparisons, with CSV and Excel export.

![Performance of the custom index against the benchmark](docs/images/performance.jpg)

## Quick start

Requires Python 3.13 or newer and [Poetry](https://python-poetry.org/).

```powershell
poetry config virtualenvs.in-project true --local
poetry install
poetry run streamlit run src/dashboard/Index_Builder.py
```

The dashboard opens on the demo index. Exclude a sector, choose **Method 5** to use the optimizer, and press **Calculate**.

On Windows, `start_dashboard.bat` starts the dashboard and opens it in the browser.

## Use current market data

The dashboard can be paired with a Bloomberg Terminal to work on current market data instead of the demo, updated daily to the previous close. This needs your own Terminal and data licence. The Bloomberg connector is not included in this repository.

Any other source works too. Save the data as CSV files in the format described in [docs/data_format.md](docs/data_format.md), and the index appears in the dashboard. Everything in `data/processed/` except the demo is ignored by Git, so licensed data is not published by accident.

**Clear stored data** at the top of the dashboard deletes the data stored in this project, after a confirmation. **Restore demo** brings the demo index back.

## How the backtest works

Each month starts from the index's members and weights at the previous close. The exclusions and weighting method are applied, and the new weights are held for every trading day of that month. Trading costs and taxes are not included.

| Path | Purpose |
|---|---|
| `src/dashboard/optimizer.py` | The optimizer |
| `src/dashboard/` | Dashboard, backtest engine and analytics |
| `src/demo_data.py` | Creates the simulated demo index |
| `data/processed/demo/` | The demo files |
| `docs/` | Optimizer method and data format |
| `tests/` | Offline tests |

## Tests

```powershell
poetry run python -m unittest discover tests
```

## Author

Maintained by [khashayarbadee](https://github.com/khashayarbadee).

## Disclaimer

For information and education only. This is not investment advice. Bloomberg, S&P, Nasdaq, Dow Jones, TSX, MSCI and GICS are trademarks of their owners, who are not affiliated with this project.
