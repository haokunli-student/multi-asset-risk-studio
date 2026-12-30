"""Unit tests enforcing mathematical & anti-lookahead risk invariants."""

import numpy as np

from src.data import generate_synthetic_returns
from src.optimizer import equal_weight, inverse_volatility_weights, min_variance_weights
from src.regime import detect_hmm_regimes_causal, detect_vol_regimes_causal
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


def test_hmm_strict_causality_and_invariants() -> None:
    df = generate_synthetic_returns(n_days=420, seed=23)
    r = compute_portfolio_returns(df, {"SPY": 0.6, "TLT": 0.4})

    hmm_orig = detect_hmm_regimes_causal(r, min_train=180, refit_every=21, alpha=0.95)
    valid = hmm_orig["stress_prob"].dropna()
    assert not valid.empty
    assert ((valid >= 0.0) & (valid <= 1.0)).all()
    assert (hmm_orig["crisis_vol_ann"].dropna() >= hmm_orig["calm_vol_ann"].dropna()).all()

    # Mutating day k and everything after k must NOT alter predictions at or before k.
    cut_idx = 300
    r_mut = r.copy()
    r_mut.iloc[cut_idx:] = -0.35
    hmm_mut = detect_hmm_regimes_causal(r_mut, min_train=180, refit_every=21, alpha=0.95)
    assert np.allclose(
        hmm_orig["stress_prob"].iloc[: cut_idx + 1].to_numpy(),
        hmm_mut["stress_prob"].iloc[: cut_idx + 1].to_numpy(),
        equal_nan=True,
    )
    assert np.allclose(
        hmm_orig["hmm_var_95"].iloc[: cut_idx + 1].to_numpy(),
        hmm_mut["hmm_var_95"].iloc[: cut_idx + 1].to_numpy(),
        equal_nan=True,
    )

    # Also verify terminal shock does not perturb the final day's predicted state.
    r_tail = r.copy()
    r_tail.iloc[-1] = -0.50
    hmm_tail = detect_hmm_regimes_causal(r_tail, min_train=180, refit_every=21, alpha=0.95)
    assert np.isclose(
        hmm_orig["stress_prob"].iloc[-1],
        hmm_tail["stress_prob"].iloc[-1],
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

    # Min-variance must achieve variance <= equal-weight variance on the fitting window.
    cov = df.tail(252).cov().to_numpy(dtype=float)
    w_eq = np.array(list(equal_weight(list(df.columns)).values()), dtype=float)
    w_mv = np.array(list(min_variance_weights(df).values()), dtype=float)
    assert float(w_mv @ cov @ w_mv) <= float(w_eq @ cov @ w_eq) + 1e-12
