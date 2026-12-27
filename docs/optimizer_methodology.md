# Exclusion-aware index tracking optimizer

This is the method behind "Method 5 — Risk Factor Hedging". It excludes stocks
the user does not want and redistributes their weight to stay close to the index
in sector, industry-group and factor space. The code is in
`src/dashboard/optimizer.py`.

---

## 1. Goal

Given an index (e.g. S&P 500) with known weights and per-stock characteristics,
build a portfolio that **matches the index's exposures as closely as possible**
while **excluding a set of tickers** the user cannot hold. The optimizer redistributes
the excluded weight across the remaining stocks so the portfolio stays close to
the index in three ways:

1. **Sector weights** (GICS Sector)
2. **Industry Group weights** (GICS Industry Group)
3. **Factor exposures** (a set of factor scores)

The user supplies three weights (lambdas) controlling how much each matters.
**Defaults: factors = 0.5, sector = 0.25, industry = 0.25.**

---

## 2. What the input data provides

| Column | Coverage |
|---|---|
| `GICS Sector`, `Industry Group` | Expected for every stock |
| Factor columns (`Quality`, `Value`, `Growth`, …) | Missing for some stocks, because the factor model does not cover every company |

**Consequences for the design:**
- Sector and industry membership is known, so the sector and industry terms of
  the objective can use **every** non-excluded stock.
- Factor data is **sometimes missing**, so the factor term can only use stocks
  with complete factor data. This is handled by the $C$ and $M$ partition (Section 4).

---

## 3. Notation

| Symbol | Meaning |
|---|---|
| $N$ | number of stocks in the index |
| $w \in \mathbb{R}^N$ | index weights, $w_i \ge 0$, $\sum_i w_i = 1$ |
| $x \in \mathbb{R}^N$ | **decision variable**: portfolio weights, $x_i \ge 0$, $\sum_i x_i = 1$ |
| $E$ | set of excluded tickers (user cannot hold) |
| $C$ | set of stocks with **complete** factor data (all $K$ factors present) |
| $M$ | set of stocks with **missing** factor data (at least one factor is `#N/A`) |
| $S$ | number of sectors |
| $I$ | number of industry groups |
| $K$ | number of factors |
| $P \in \lbrace 0,1 \rbrace ^{N\times S}$ | sector membership matrix: $P_{i,s}=1$ if stock $i$ is in sector $s$ |
| $Q \in \lbrace 0,1 \rbrace ^{N\times I}$ | industry membership matrix: $Q_{i,g}=1$ if stock $i$ is in industry group $g$ |
| $F \in \mathbb{R}^{N\times K}$ | factor loading matrix: $F_{i,k}$ = factor $k$ score of stock $i$ |
| $F_C \in \mathbb{R}^{\lvert C\rvert\times K}$ | factor matrix **restricted to rows in $C$** (the $M$ rows are absent) |
| $x_C$ | portfolio weights restricted to stocks in $C$ |
| $w_C$ | index weights restricted to stocks in $C$ |
| $\lambda_s, \lambda_I, \lambda_f$ | penalty weights (lambdas) for sector, industry, factors |

---

## 4. The core idea: partition by data availability, not by freezing

Every stock falls into one of these buckets (they overlap):

- **$E$** = user-excluded tickers (cannot hold at all).
- **$C$** = stocks with **complete factor data** (all $K$ factors present).
- **$M$** = stocks with **missing factor data** (at least one `#N/A`).

What can each stock contribute to the objective?

| Stock type | Sector info | Industry info | Factor info |
|---|---|---|---|
| $C$ (complete) | ✓ | ✓ | ✓ |
| $M$ (missing) | ✓ | ✓ | ✗ |
| $E$ (excluded) | — | — | — |

**The design principle:** let every non-excluded stock be a **free decision
variable**, but only let $C$ stocks appear in the factor term. $M$ is not frozen at
pro-rata weight, and one convex program handles all stocks together.

> **Why not freeze $M$ at pro-rata weight?** Freezing $M$ is exactly this single
> QP **plus** extra hard constraints $x_i = w_i/(1-e)$ for $i \in M$. Adding
> constraints can only shrink the feasible region, so the frozen solution can
> never beat (and usually loses to) the free solution. Freezing also throws away
> $M$'s known sector/industry info and forces $C$ to match the wrong (full-index)
> target, causing double-counting. The single QP avoids all of this.

---

## 5. Input data and preprocessing

Input is a CSV with one row per stock, columns including:
`ticker`, `GICS Sector`, `Industry Group`, `Index Weight (%)`, and one column per
factor (e.g. `Quality`, `Value`, `Growth`, `Momentum`, `Size`, `Volatility`,
`Dividend Yield`, `Beta`, `Liquidity`, `Profitability`, `Leverage`).

### Step 5.1 — Normalize index weights

The `Index Weight (%)` column is in **percent** (e.g. `5.25` means 5.25%). Convert to fractions and renormalize so they sum to exactly 1:

$$w_i = \frac{\text{weight}_i / 100}{\sum_j \text{weight}_j / 100}$$

### Step 5.2 — Partition stocks into $C$ and $M$

- A stock is in **$C$** if **all** $K$ factor columns are present (not `#N/A`,
  not blank, not NaN).
- A stock is in **$M$** if **any** factor column is missing.
- Missing values are not imputed. The $M$ rows are left out of the factor term
  (Section 7, Term 3).

### Step 5.3 — Build membership matrices $P$ and $Q$ (over ALL stocks)

- Enumerate the unique values of `GICS Sector` → assign each an index $1..S$.
- Enumerate the unique values of `Industry Group` → assign each an index $1..I$.
- Set $P_{i,s}=1$ if stock $i$'s sector equals sector $s$, else 0. Same for $Q$.
- **Include every non-excluded stock** — both $C$ and $M$ — because sector and
  industry are expected to be present (Section 2).

### Step 5.4 — Build factor matrix $F_C$ (over $C$ only)

- Select the $K$ factor columns.
- Keep only the rows of stocks in $C$. The result is $F_C \in \mathbb{R}^{\lvert C\rvert\times K}$.
- The $M$ rows simply do not appear. **No imputation, no zeros in a full matrix —
  just exclude the rows.**

### Step 5.5 — Compute index targets

These are the values the portfolio must reproduce:

- Index sector weights: $y = P^\top w \in \mathbb{R}^S$ (uses all stocks)
- Index industry weights: $z = Q^\top w \in \mathbb{R}^I$ (uses all stocks)
- Index factor exposures: $f_C = F_C^\top w_C \in \mathbb{R}^K$ (uses $C$ only)

> **Why $f_C = F_C^\top w_C$ and not $F^\top w$?** The full-index factor exposure
> $F^\top w$ would include $M$'s *unknown* factor contribution. Since the factors
> are z-scores (mean 0), treating a missing factor as **neutral (0)** is the
> principled choice. $F_C^\top w_C$ is exactly that: $M$ implicitly contributes 0
> to every factor. This is mathematically identical to "impute the mean" but
> requires no fabricated numbers.

---

## 6. Decision variables & constraints

**Decision variable:** $x \in \mathbb{R}^N$ (portfolio weights).

**Constraints:**
1. **Fully invested:** $\sum_{i=1}^N x_i = 1$
2. **Long-only:** $x_i \ge 0$ for all $i$
3. **Exclusions:** $x_i = 0$ for all $i \in E$

A maximum weight per stock and a turnover limit are not implemented.

---

## 7. Objective function

Minimize the weighted sum of three deviation terms:

$$\min_x \quad \lambda_s D_s(x) + \lambda_I D_I(x) + \lambda_f D_f(x)$$

### Term 1 — Sector deviation (L1 / Total Variation) — uses ALL stocks

$$D_s(x) = \frac{1}{2}\sum_{s=1}^{S} \left| (P^\top x)_s - y_s \right| = \frac{1}{2}\lVert P^\top x - y\rVert_1$$

This is the **Total Variation** distance: the fraction of the portfolio's capital
that sits in the "wrong" sector relative to the index. Range $[0,1]$.

### Term 2 — Industry Group deviation (L1 / Total Variation) — uses ALL stocks

$$D_I(x) = \frac{1}{2}\sum_{g=1}^{I} \left| (Q^\top x)_g - z_g \right| = \frac{1}{2}\lVert Q^\top x - z\rVert_1$$

Same structure as Term 1, at the finer industry-group granularity.

### Term 3 — Factor exposure deviation (Euclidean, squared) — uses $C$ only

$$D_f(x) = \sum_{k=1}^{K} \left( (F_C^\top x_C)_k - f_{C,k} \right)^2 = \lVert F_C^\top x_C - f_C\rVert_2^2$$

This is the **squared Euclidean norm** of the factor-exposure deviation vector.
It collapses all $K$ factor deviations into a single scalar. (Squared, not plain
norm — this keeps it a convex quadratic and is the standard choice.)

**Note:** $x_C$ is just the sub-vector of $x$ for stocks in $C$. The $M$ stocks
are free variables in the sector/industry terms but contribute nothing to the
factor term.

---

## 8. The lambdas (weights)

The user provides three weights. **Defaults if not provided:**
$$\lambda_f = 0.5, \qquad \lambda_s = 0.25, \qquad \lambda_I = 0.25$$

**Important:** only the *ratios* matter. Multiplying all three by the same
constant does not change the optimal portfolio. So the defaults are equivalent to
$\lambda_s : \lambda_I : \lambda_f = 1 : 1 : 2$.

**Scale note:** Terms 1 and 2 are both in $[0,1]$, so $\lambda_s$ and $\lambda_I$ are
directly comparable. Term 3 is a sum of squared factor differences and is not
normalized, so $\lambda_f$ is not on the same scale. The dashboard lets the user change
all three.

---

## 9. Why this is solvable (convexity)

- $D_s$ and $D_I$ are L1 norms of **linear** functions of $x$ → convex.
- $D_f$ is a squared L2 norm of a **linear** function of $x$ → convex (it's a
  quadratic form $x^\top F_C F_C^\top x$ with $F_C F_C^\top \succeq 0$).
- Sum of convex functions → convex.
- Constraints ($\sum x = 1$, $x \ge 0$, $x_E = 0$) define a convex polytope.

Therefore the problem is a **convex program**: any local optimum is the global
optimum, and it solves quickly and reliably.

---

## 10. How the code solves it

`solve_risk_factor_weights()` in `src/dashboard/optimizer.py` prepares the inputs
as in Section 5, builds the problem in [CVXPY](https://www.cvxpy.org/) and solves
it with the default solver, with SCS as a fallback. Weights below $10^{-6}$ are set
to zero and the rest are renormalized to sum to 1.

---

## 11. Outputs

- **Portfolio weights** $x^{\ast}$ for every stock that is held.
- **Deviations** $D_s(x^{\ast})$, $D_I(x^{\ast})$ and $D_f(x^{\ast})$, from `achieved_deviations()`,
  which show how closely the portfolio matches the index.

---

## 12. Edge cases & notes

- **Excluded weight must be redistributed.** If the excluded tickers carry a large
  share of the index, the optimizer will push weight into the closest substitutes
  (same sector/industry, similar factors). This is expected.
- **Industry Group is a refinement of Sector** in GICS. Matching industry groups
  exactly also matches sectors. If the user wants to avoid redundancy, they may set
  $\lambda_s = 0$ and rely on $\lambda_I$ alone.
- **Missing factor data is handled by the $C$ and $M$ partition** (Sections 4–5).
  No imputation is performed; $M$ stocks simply don't appear in the factor term.
- **Sector/industry data is expected to be complete**, so $P$ and $Q$ cover every
  non-excluded stock. A stock with a missing sector or industry stays in the universe but
  does not count towards any sector or industry target.
- **Duplicate tickers** (e.g. `GOOG`/`GOOGL`, `FOX`/`FOXA`) are distinct rows and
  treated as separate assets.
