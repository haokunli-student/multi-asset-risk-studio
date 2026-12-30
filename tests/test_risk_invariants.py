"""Unit tests enforcing mathematical & anti-lookahead risk invariants."""

import numpy as np

from src.data import generate_synthetic_returns
from src.optimizer import equal_weight, inverse_volatility_weights, min_variance_weights
from src.regime import detect_vol_regimes_causal
from src.risk_engine import (
    compute_portfolio_returns,
    historical_var_cvar,
    monte_carlo_var_cvar,
    parametric_var_cvar,
    rolling_historical_var,
)


def test_cvar_ge_var_invariants() -> None:
    df = generate_synthetic_returns(n_days=500, seed=7)
    r = compute_portfolio_returns(df, {"SPY": 0.6, "TLT": 0.4})
    for fn in (historical_var_cvar, parametric_var_cvar, monte_carlo_var_cvar):
        var_loss, cvar_loss = fn(r, alpha=0.95)
        assert cvar_loss >= var_loss - 1e-12


def test_rolling_var_and_regime_no_lookahead() -> None:
    df = generate_synthetic_returns(n_days=400, seed=11)
    r = compute_portfolio_returns(df, {"SPY": 0.6, "TLT": 0.4})
    r_mut = r.copy()
    r_mut.iloc[-1] = -0.50

    var_orig = rolling_historical_var(r, window=60, alpha=0.95)
    var_mut = rolling_historical_var(r_mut, window=60, alpha=0.95)
    assert np.isclose(var_orig.iloc[-1], var_mut.iloc[-1], equal_nan=True)

    reg_orig = detect_vol_regimes_causal(r)
    reg_mut = detect_vol_regimes_causal(r_mut)
    assert np.isclose(
        reg_orig["stress_prob"].iloc[-1],
        reg_mut["stress_prob"].iloc[-1],
        equal_nan=True,
    )


def test_optimizer_weights_simplex() -> None:
    df = generate_synthetic_returns(n_days=300, seed=19)
    for w in (
        equal_weight(list(df.columns)),
        inverse_volatility_weights(df),
        min_variance_weights(df),
    ):
        vals = np.array(list(w.values()), dtype=float)
        assert np.all(vals >= -1e-12)
        assert np.isclose(vals.sum(), 1.0, atol=1e-9)
