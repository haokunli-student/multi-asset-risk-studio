"""Portfolio risk metrics: Historical/Parametric VaR, CVaR, Rolling VaR, and Monte Carlo."""

import numpy as np
import pandas as pd
from scipy.stats import norm


def compute_portfolio_returns(asset_returns: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Compute daily portfolio returns given a weight dictionary."""
    cols = [c for c in weights if c in asset_returns.columns]
    if not cols:
        raise ValueError("No overlapping tickers between weights and asset_returns.")
    w = np.array([weights[c] for c in cols], dtype=float)
    w = w / np.sum(np.abs(w)) if np.sum(np.abs(w)) > 0 else w
    sub = asset_returns[cols].dropna()
    return pd.Series(sub.to_numpy() @ w, index=sub.index, name="portfolio_return")


def historical_var_cvar(returns: pd.Series, alpha: float = 0.95) -> tuple[float, float]:
    """Return positive loss magnitudes (VaR, CVaR) at confidence level alpha."""
    if not 0.5 < alpha < 1.0:
        raise ValueError("alpha must be in (0.5, 1.0).")
    clean = returns.dropna().to_numpy(dtype=float)
    if clean.size == 0:
        raise ValueError("Empty return series.")
    q = np.quantile(clean, 1.0 - alpha)
    tail = clean[clean <= q]
    var_loss = float(-q)
    cvar_loss = float(-tail.mean()) if tail.size > 0 else var_loss
    return var_loss, max(cvar_loss, var_loss)


def parametric_var_cvar(returns: pd.Series, alpha: float = 0.95) -> tuple[float, float]:
    """Normal-distribution VaR and CVaR expressed as positive loss magnitudes."""
    clean = returns.dropna().to_numpy(dtype=float)
    mu = float(np.mean(clean))
    sigma = float(np.std(clean, ddof=1))
    z = float(norm.ppf(1.0 - alpha))
    var_loss = -(mu + z * sigma)
    cvar_loss = -(mu - sigma * float(norm.pdf(z)) / (1.0 - alpha))
    return float(var_loss), float(max(cvar_loss, var_loss))


def rolling_historical_var(
    returns: pd.Series, window: int = 60, alpha: float = 0.95
) -> pd.Series:
    """Strictly lagged rolling historical VaR (positive loss magnitude)."""
    q = returns.rolling(window).quantile(1.0 - alpha).shift(1)
    return (-q).rename(f"rolling_var_{int(alpha * 100)}")


def exceedance_rate(returns: pd.Series, rolling_var: pd.Series) -> float:
    """Fraction of days where realized loss (-r_t) exceeds lagged VaR_t."""
    aligned = pd.concat([returns.rename("r"), rolling_var.rename("var")], axis=1).dropna()
    if aligned.empty:
        return float("nan")
    breaches = (-aligned["r"]) > aligned["var"]
    return float(breaches.mean())


def monte_carlo_var_cvar(
    returns: pd.Series,
    alpha: float = 0.95,
    horizon_days: int = 10,
    n_sims: int = 10000,
    seed: int = 42,
) -> tuple[float, float]:
    """Gaussian Monte Carlo multi-day VaR and CVaR (positive loss magnitudes)."""
    clean = returns.dropna().to_numpy(dtype=float)
    mu = float(np.mean(clean))
    sigma = float(np.std(clean, ddof=1))
    rng = np.random.default_rng(seed)
    sims = rng.normal(loc=mu, scale=sigma, size=(n_sims, horizon_days))
    cum_ret = np.prod(1.0 + sims, axis=1) - 1.0
    q = np.quantile(cum_ret, 1.0 - alpha)
    tail = cum_ret[cum_ret <= q]
    var_loss = float(-q)
    cvar_loss = float(-tail.mean()) if tail.size > 0 else var_loss
    return var_loss, max(cvar_loss, var_loss)


def performance_summary(returns: pd.Series, ann_factor: int = 252) -> dict[str, float]:
    """Compute annualized return, volatility, Sharpe, MaxDD, and 95% VaR/CVaR."""
    clean = returns.dropna()
    ann_ret = float((1.0 + clean.mean()) ** ann_factor - 1.0)
    ann_vol = float(clean.std(ddof=1) * np.sqrt(ann_factor))
    sharpe = float(ann_ret / ann_vol) if ann_vol > 0 else 0.0
    equity = (1.0 + clean).cumprod()
    dd = equity / equity.cummax() - 1.0
    max_dd = float(dd.min())
    var95, cvar95 = historical_var_cvar(clean, alpha=0.95)
    return {
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "var_95": var95,
        "cvar_95": cvar95,
    }
