"""
Method 5 — Risk Factor Hedging.

Implements the single convex program from docs/optimizer_methodology.md:

    min_x  lambda_s * D_s(x) + lambda_I * D_I(x) + lambda_f * D_f(x)

    D_s(x) = 0.5 * ||P^T x - y||_1     (sector deviation, ALL non-excluded stocks)
    D_I(x) = 0.5 * ||Q^T x - z||_1     (industry deviation, ALL non-excluded stocks)
    D_f(x) = ||F_C^T x_C - f_C||_2^2   (factor deviation, C stocks only)

    s.t.  sum(x) == 1, x >= 0, x_i == 0 for i in excluded

See the document for the full derivation. Key points:
- y, z (sector/industry targets) are computed from the ORIGINAL index
  weights over ALL stocks (not renormalized after exclusion) — the
  optimizer is explicitly asked to reproduce the untouched index's
  sector/industry distribution as closely as it can, given the exclusion
  constraint.
- C = stocks with every factor column present; M = stocks missing at
  least one factor. M stocks are still free variables in the sector/
  industry terms (their sector/industry is always known) but contribute
  nothing to the factor term. Missing factors are not imputed.
- f_C = F_C^T w_C uses the RAW (not renormalized) index weights of C
  stocks, which implicitly treats M's factor contribution as neutral
  (0), matching the doc's reasoning in section 5.5.
"""
from typing import Optional

import numpy as np
import pandas as pd
import cvxpy as cp

FACTOR_COLUMNS = [
    "Quality", "Value", "Growth", "Momentum", "Size",
    "Volatility", "Dividend Yield", "Beta", "Liquidity",
    "Profitability", "Leverage",
]

DEFAULT_LAMBDA_SECTOR = 0.25
DEFAULT_LAMBDA_INDUSTRY = 0.25
DEFAULT_LAMBDA_FACTOR = 0.5

WEIGHTS_COLUMNS = [
    "ticker", "ISIN", "Full Company Name", "GICS Sector", "Industry Group",
    "Price", "weight",
]


class OptimizerError(Exception):
    pass


def solve_risk_factor_weights(
    membership_df: pd.DataFrame,
    excluded_tickers: set,
    excluded_sectors: Optional[set] = None,
    excluded_industry_groups: Optional[set] = None,
    lambda_sector: float = DEFAULT_LAMBDA_SECTOR,
    lambda_industry: float = DEFAULT_LAMBDA_INDUSTRY,
    lambda_factor: float = DEFAULT_LAMBDA_FACTOR,
    tolerance: float = 1e-6,
) -> pd.DataFrame:
    """Returns a DataFrame in the same shape as index_engine's other
    weighting methods (WEIGHTS_COLUMNS), with the optimized weight for
    every non-excluded stock (near-zero weights dropped)."""
    excluded_sectors = excluded_sectors or set()
    excluded_industry_groups = excluded_industry_groups or set()

    # --- Step 5.1: normalize index weights over ALL stocks -----------------
    df = membership_df.dropna(subset=["Index Weight (%)", "ISIN"]).reset_index(drop=True)
    N = len(df)
    if N == 0:
        return pd.DataFrame(columns=WEIGHTS_COLUMNS)

    w = df["Index Weight (%)"].to_numpy(dtype=float) / 100.0
    w_sum = w.sum()
    w = w / w_sum if w_sum > 0 else w

    excl_mask = (
        df["ticker"].isin(excluded_tickers)
        | (df["GICS Sector"].isin(excluded_sectors) if excluded_sectors else False)
        | (df["Industry Group"].isin(excluded_industry_groups) if excluded_industry_groups else False)
    ).to_numpy()
    if excl_mask.all():
        raise OptimizerError("All stocks are excluded — nothing left to optimize over.")

    # --- Step 5.2: partition into C (complete factor data) and M (missing) -
    available_factor_cols = [c for c in FACTOR_COLUMNS if c in df.columns]
    if not available_factor_cols:
        raise OptimizerError("No factor columns found in the membership data — can't run Method 5.")
    c_mask = df[available_factor_cols].notna().all(axis=1).to_numpy()

    # --- Step 5.3: sector / industry membership matrices, over ALL stocks --
    P = pd.get_dummies(df["GICS Sector"]).to_numpy(dtype=float)   # N x S
    Q = pd.get_dummies(df["Industry Group"]).to_numpy(dtype=float)  # N x I

    # --- Step 5.4: factor matrix restricted to C ----------------------------
    F_C = df.loc[c_mask, available_factor_cols].to_numpy(dtype=float)  # |C| x K
    w_C = w[c_mask]

    # --- Step 5.5: targets ---------------------------------------------------
    y = P.T @ w      # sector targets (S,)
    z = Q.T @ w      # industry targets (I,)
    f_C = F_C.T @ w_C  # factor targets (K,)  — M implicitly contributes 0

    # --- Decision variable + constraints -------------------------------------
    x = cp.Variable(N, nonneg=True)
    constraints = [cp.sum(x) == 1]
    excl_idx = np.where(excl_mask)[0]
    if len(excl_idx) > 0:
        constraints.append(x[excl_idx] == 0)

    # --- Objective -------------------------------------------------------------
    D_s = 0.5 * cp.norm1(P.T @ x - y)
    D_I = 0.5 * cp.norm1(Q.T @ x - z)
    c_idx = np.where(c_mask)[0]
    if len(c_idx) > 0:
        x_C = x[c_idx]
        D_f = cp.sum_squares(F_C.T @ x_C - f_C)
    else:
        D_f = 0  # no stocks with complete factor data — factor term drops out

    objective = cp.Minimize(lambda_sector * D_s + lambda_industry * D_I + lambda_factor * D_f)
    problem = cp.Problem(objective, constraints)

    try:
        problem.solve()
    except cp.error.SolverError:
        problem.solve(solver=cp.SCS)

    if x.value is None:
        raise OptimizerError(f"Optimizer failed to find a solution (status: {problem.status}).")

    # --- Post-process: clip, zero tiny weights, renormalize -------------------
    x_val = np.clip(x.value, 0, None)
    x_val[x_val < tolerance] = 0.0
    total = x_val.sum()
    if total <= 0:
        raise OptimizerError("Optimizer returned an all-zero solution.")
    x_val = x_val / total

    df = df.assign(weight=x_val, market_cap=np.nan)
    result = df[df["weight"] > 0].copy()
    return result[WEIGHTS_COLUMNS].sort_values("weight", ascending=False).reset_index(drop=True)


def achieved_deviations(
    membership_df: pd.DataFrame, weights_df: pd.DataFrame
) -> dict:
    """How close the *achieved* portfolio
    actually got to the index's sector/industry/factor targets. Useful to
    show alongside the optimizer output so the user can see the trade-off."""
    df = membership_df.dropna(subset=["Index Weight (%)", "ISIN"]).reset_index(drop=True)
    w = df["Index Weight (%)"].to_numpy(dtype=float) / 100.0
    w = w / w.sum() if w.sum() > 0 else w

    sector_target = pd.Series(w, index=df.index).groupby(df["GICS Sector"]).sum()
    industry_target = pd.Series(w, index=df.index).groupby(df["Industry Group"]).sum()

    x = weights_df.set_index("ISIN")["weight"]
    merged_sector = df.set_index("ISIN")["GICS Sector"]
    achieved_sector = x.groupby(merged_sector.reindex(x.index)).sum()
    merged_industry = df.set_index("ISIN")["Industry Group"]
    achieved_industry = x.groupby(merged_industry.reindex(x.index)).sum()

    d_s = 0.5 * (achieved_sector.reindex(sector_target.index).fillna(0) - sector_target).abs().sum()
    d_i = 0.5 * (achieved_industry.reindex(industry_target.index).fillna(0) - industry_target).abs().sum()

    available_factor_cols = [c for c in FACTOR_COLUMNS if c in df.columns]
    c_mask = df[available_factor_cols].notna().all(axis=1)
    f_target = df.loc[c_mask, available_factor_cols].to_numpy(dtype=float).T @ w[c_mask.to_numpy()]
    achieved_x_c = weights_df.set_index("ISIN")["weight"].reindex(df.loc[c_mask, "ISIN"]).fillna(0).to_numpy()
    f_achieved = df.loc[c_mask, available_factor_cols].to_numpy(dtype=float).T @ achieved_x_c
    d_f = float(np.sum((f_achieved - f_target) ** 2))

    return {"sector_deviation": float(d_s), "industry_deviation": float(d_i), "factor_deviation": d_f}
