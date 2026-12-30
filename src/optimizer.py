"""Portfolio construction & risk-budgeting optimizers."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def equal_weight(tickers: list[str]) -> dict[str, float]:
    n = len(tickers)
    if n == 0:
        raise ValueError("tickers must be non-empty.")
    return {t: 1.0 / n for t in tickers}


def inverse_volatility_weights(returns: pd.DataFrame, lookback: int = 252) -> dict[str, float]:
    """Risk-parity proxy: weight inversely proportional to trailing realized volatility."""
    window = returns.tail(lookback).dropna()
    vols = window.std(ddof=1).replace(0.0, np.nan).dropna()
    inv = 1.0 / vols
    weights = inv / inv.sum()
    return {str(k): float(v) for k, v in weights.items()}


def min_variance_weights(returns: pd.DataFrame, lookback: int = 252) -> dict[str, float]:
    """Long-only minimum-variance portfolio weights summing to 1."""
    window = returns.tail(lookback).dropna()
    # Scale daily covariance to annualized variance so SLSQP gradients are well-conditioned.
    cov = window.cov().to_numpy(dtype=float) * 252.0
    n = cov.shape[0]
    init = np.ones(n) / n
    bounds = [(0.0, 1.0)] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    res = minimize(
        lambda w: float(w @ cov @ w),
        init,
        jac=lambda w: 2.0 * (cov @ w),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w = res.x if res.success else init
    w = np.clip(w, 0.0, 1.0)
    w = w / np.sum(w)
    return {str(col): float(val) for col, val in zip(window.columns, w)}
