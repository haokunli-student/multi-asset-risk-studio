"""Causal market-regime detection: vol-regime baseline & pure-NumPy 2-state Gaussian HMM."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd


def detect_vol_regimes_causal(
    returns: pd.Series,
    short_window: int = 20,
    long_window: int = 252,
    stress_ratio: float = 1.35,
) -> pd.DataFrame:
    """Strictly causal baseline regime indicator (shifted by 1 day to avoid lookahead)."""
    short_vol = returns.rolling(short_window).std().shift(1) * np.sqrt(252.0)
    long_vol = returns.rolling(long_window, min_periods=60).std().shift(1) * np.sqrt(252.0)
    ratio = short_vol / long_vol.replace(0.0, np.nan)
    stress_prob = (1.0 / (1.0 + np.exp(-3.0 * (ratio - stress_ratio)))).clip(0.0, 1.0)
    regime = np.where(stress_prob >= 0.5, "Crisis / High-Vol", "Calm / Normal")
    return pd.DataFrame(
        {
            "short_vol_ann": short_vol,
            "long_vol_ann": long_vol,
            "stress_prob": stress_prob,
            "regime": regime,
        },
        index=returns.index,
    )


@dataclass(frozen=True)
class GaussianHMM2State:
    """Fitted parameters for a 2-state Gaussian HMM (state 0 = calm, state 1 = crisis)."""

    pi: np.ndarray
    transmat: np.ndarray
    means: np.ndarray
    stds: np.ndarray


def _logsumexp(arr: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    m = np.max(arr, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(arr - m), axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)


def _norm_cdf_approx(z: np.ndarray) -> np.ndarray:
    """Vectorized pure-NumPy standard normal CDF (Abramowitz & Stegun 7.1.26, err < 1.5e-7)."""
    x = z / np.sqrt(2.0)
    sign = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = (
        ((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592
    ) * t
    erf_approx = sign * (1.0 - poly * np.exp(-ax * ax))
    return 0.5 * (1.0 + erf_approx)


def _log_gaussian_pdf(x: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    """Return log N(x_t | mu_k, sigma_k^2) matrix of shape (T, 2)."""
    diff = (x[:, None] - means[None, :]) / stds[None, :]
    return -0.5 * (np.log(2.0 * np.pi) + 2.0 * np.log(stds[None, :]) + diff * diff)


def _canonicalize_states(params: GaussianHMM2State) -> GaussianHMM2State:
    """Enforce state 0 = lower volatility (calm) and state 1 = higher volatility (crisis)."""
    if params.stds[0] <= params.stds[1]:
        return params
    order = np.array([1, 0])
    return GaussianHMM2State(
        pi=params.pi[order],
        transmat=params.transmat[np.ix_(order, order)],
        means=params.means[order],
        stds=params.stds[order],
    )


def _fit_gaussian_hmm_em(
    x: np.ndarray,
    max_iter: int = 30,
    tol: float = 1e-4,
    min_std: float = 1e-4,
    init_params: GaussianHMM2State | None = None,
) -> GaussianHMM2State:
    """Pure-NumPy scaled Baum-Welch EM for a 2-state Gaussian HMM (fast scalar loop)."""
    n = len(x)
    if init_params is not None:
        pi0, pi1 = float(init_params.pi[0]), float(init_params.pi[1])
        a00, a01 = float(init_params.transmat[0, 0]), float(init_params.transmat[0, 1])
        a10, a11 = float(init_params.transmat[1, 0]), float(init_params.transmat[1, 1])
        mu0, mu1 = float(init_params.means[0]), float(init_params.means[1])
        s0 = max(float(init_params.stds[0]), min_std)
        s1 = max(float(init_params.stds[1]), min_std)
    else:
        med = float(np.median(x))
        abs_dev = np.abs(x - med)
        cutoff = float(np.quantile(abs_dev, 0.75))
        high_mask = abs_dev >= cutoff
        low_mask = ~high_mask

        base_std = max(float(np.std(x, ddof=1)) if n > 1 else min_std, min_std)
        mu0 = float(np.mean(x[low_mask])) if np.any(low_mask) else med
        mu1 = float(np.mean(x[high_mask])) if np.any(high_mask) else med
        s0 = max(float(np.std(x[low_mask])) if np.sum(low_mask) > 2 else base_std * 0.6, min_std)
        s1 = max(
            float(np.std(x[high_mask])) if np.sum(high_mask) > 2 else base_std * 1.8,
            s0 * 1.5,
            min_std,
        )
        pi0, pi1 = 0.85, 0.15
        a00, a01 = 0.97, 0.03
        a10, a11 = 0.08, 0.92

    inv_sqrt_2pi = 1.0 / np.sqrt(2.0 * np.pi)
    prev_ll = -np.inf
    alpha0 = [0.0] * n
    alpha1 = [0.0] * n
    scales = [1.0] * n
    beta0 = [1.0] * n
    beta1 = [1.0] * n
    gamma0 = np.empty(n, dtype=float)
    gamma1 = np.empty(n, dtype=float)

    for _ in range(max_iter):
        # Vectorized Gaussian emission densities (shift log-emissions slightly only if underflow)
        d0 = (x - mu0) / s0
        d1 = (x - mu1) / s1
        log_b0 = -0.5 * d0 * d0 - np.log(s0)
        log_b1 = -0.5 * d1 * d1 - np.log(s1)
        log_shift = np.maximum(log_b0, log_b1)
        b0 = (np.exp(log_b0 - log_shift) * inv_sqrt_2pi).tolist()
        b1 = (np.exp(log_b1 - log_shift) * inv_sqrt_2pi).tolist()
        shift_sum = float(np.sum(log_shift))

        # Scaled forward pass in pure Python floats
        c0 = pi0 * b0[0]
        c1 = pi1 * b1[0]
        sc = c0 + c1
        if sc <= 1e-300:
            sc = 1e-300
        alpha0[0] = c0 / sc
        alpha1[0] = c1 / sc
        scales[0] = sc
        log_sc_sum = float(np.log(sc))

        for t in range(1, n):
            p0 = alpha0[t - 1]
            p1 = alpha1[t - 1]
            c0 = (p0 * a00 + p1 * a10) * b0[t]
            c1 = (p0 * a01 + p1 * a11) * b1[t]
            sc = c0 + c1
            if sc <= 1e-300:
                sc = 1e-300
            inv_sc = 1.0 / sc
            alpha0[t] = c0 * inv_sc
            alpha1[t] = c1 * inv_sc
            scales[t] = sc
            log_sc_sum += float(np.log(sc))

        ll = log_sc_sum + shift_sum

        # Scaled backward pass & transition accumulation in one loop
        beta0[n - 1] = 1.0
        beta1[n - 1] = 1.0
        xi00 = 0.0
        xi01 = 0.0
        xi10 = 0.0
        xi11 = 0.0
        for t in range(n - 2, -1, -1):
            nb0 = b0[t + 1] * beta0[t + 1]
            nb1 = b1[t + 1] * beta1[t + 1]
            inv_sc = 1.0 / scales[t + 1]
            bt0 = (a00 * nb0 + a01 * nb1) * inv_sc
            bt1 = (a10 * nb0 + a11 * nb1) * inv_sc
            beta0[t] = bt0
            beta1[t] = bt1

            at0 = alpha0[t]
            at1 = alpha1[t]
            xi00 += at0 * a00 * nb0 * inv_sc
            xi01 += at0 * a01 * nb1 * inv_sc
            xi10 += at1 * a10 * nb0 * inv_sc
            xi11 += at1 * a11 * nb1 * inv_sc

        g0 = np.asarray(alpha0, dtype=float) * np.asarray(beta0, dtype=float)
        g1 = np.asarray(alpha1, dtype=float) * np.asarray(beta1, dtype=float)
        gs = np.maximum(g0 + g1, 1e-300)
        gamma0[:] = g0 / gs
        gamma1[:] = g1 / gs

        # M-step with weak Dirichlet smoothing to keep states ergodic
        pi_sum = float(gamma0[0] + gamma1[0]) + 0.2
        pi0 = (float(gamma0[0]) + 0.1) / pi_sum
        pi1 = (float(gamma1[0]) + 0.1) / pi_sum

        r0 = xi00 + 2.0 + xi01 + 0.2
        r1 = xi10 + 0.2 + xi11 + 1.5
        a00, a01 = (xi00 + 2.0) / r0, (xi01 + 0.2) / r0
        a10, a11 = (xi10 + 0.2) / r1, (xi11 + 1.5) / r1

        w0 = float(np.sum(gamma0)) + 1e-8
        w1 = float(np.sum(gamma1)) + 1e-8
        mu0 = float(np.dot(gamma0, x)) / w0
        mu1 = float(np.dot(gamma1, x)) / w1
        s0 = float(np.sqrt(max(float(np.dot(gamma0, (x - mu0) ** 2)) / w0, min_std * min_std)))
        s1 = float(np.sqrt(max(float(np.dot(gamma1, (x - mu1) ** 2)) / w1, min_std * min_std)))

        if abs(ll - prev_ll) < tol:
            break
        prev_ll = ll

    return _canonicalize_states(
        GaussianHMM2State(
            pi=np.array([pi0, pi1], dtype=float),
            transmat=np.array([[a00, a01], [a10, a11]], dtype=float),
            means=np.array([mu0, mu1], dtype=float),
            stds=np.array([s0, s1], dtype=float),
        )
    )


def _forward_filter_step(
    alpha_prev: np.ndarray, obs: float, params: GaussianHMM2State
) -> np.ndarray:
    """Single-step Bayes update P(S_t | r_{0:t}) from P(S_{t-1} | r_{0:t-1}) and r_t."""
    pred = alpha_prev @ params.transmat
    log_pred = np.log(np.clip(pred, 1e-12, 1.0))
    log_lik = _log_gaussian_pdf(np.array([obs], dtype=float), params.means, params.stds)[0]
    log_post = log_pred + log_lik
    log_post -= float(_logsumexp(log_post, axis=0))
    return np.exp(log_post)


def _forward_filter_last(x: np.ndarray, params: GaussianHMM2State) -> np.ndarray:
    """Run strictly forward filter on x and return final posterior P(S_{T-1} | x_{0:T-1})."""
    mu0, mu1 = float(params.means[0]), float(params.means[1])
    s0, s1 = float(params.stds[0]), float(params.stds[1])
    a00, a01 = float(params.transmat[0, 0]), float(params.transmat[0, 1])
    a10, a11 = float(params.transmat[1, 0]), float(params.transmat[1, 1])
    d0 = (x - mu0) / s0
    d1 = (x - mu1) / s1
    log_b0 = -0.5 * d0 * d0 - np.log(s0)
    log_b1 = -0.5 * d1 * d1 - np.log(s1)
    log_shift = np.maximum(log_b0, log_b1)
    b0 = np.exp(log_b0 - log_shift).tolist()
    b1 = np.exp(log_b1 - log_shift).tolist()
    p0 = float(params.pi[0]) * b0[0]
    p1 = float(params.pi[1]) * b1[0]
    sc = p0 + p1
    if sc <= 1e-300:
        sc = 1e-300
    a0, a1 = p0 / sc, p1 / sc
    for t in range(1, len(x)):
        c0 = (a0 * a00 + a1 * a10) * b0[t]
        c1 = (a0 * a01 + a1 * a11) * b1[t]
        sc = c0 + c1
        if sc <= 1e-300:
            sc = 1e-300
        inv_sc = 1.0 / sc
        a0, a1 = c0 * inv_sc, c1 * inv_sc
    return np.array([a0, a1], dtype=float)


def _mixture_var_loss(
    p_crisis: float, means: np.ndarray, stds: np.ndarray, alpha: float = 0.95
) -> float:
    """Exact VaR loss magnitude for a 2-component Gaussian mixture via bisection."""
    target = 1.0 - alpha
    p_calm = 1.0 - p_crisis
    mu0, mu1 = float(means[0]), float(means[1])
    inv_s0 = 1.0 / (float(stds[0]) * math.sqrt(2.0))
    inv_s1 = 1.0 / (float(stds[1]) * math.sqrt(2.0))
    lo = min(mu0 - 8.0 * float(stds[0]), mu1 - 8.0 * float(stds[1]))
    hi = max(mu0 + 4.0 * float(stds[0]), mu1 + 4.0 * float(stds[1]))
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        cdf = 0.5 * (
            p_calm * (1.0 + math.erf((mid - mu0) * inv_s0))
            + p_crisis * (1.0 + math.erf((mid - mu1) * inv_s1))
        )
        if cdf < target:
            lo = mid
        else:
            hi = mid
    return -0.5 * (lo + hi)


def detect_hmm_regimes_causal(
    returns: pd.Series,
    min_train: int = 252,
    refit_every: int = 63,
    threshold: float = 0.50,
    alpha: float = 0.95,
    max_iter: int = 30,
) -> pd.DataFrame:
    """Strictly causal expanding-window forward-filtered 2-state Gaussian HMM.

    At every date t, parameters and state posteriors depend ONLY on returns[:t]
    (strictly before day t's return is observed). No backward smoothing is used
    for inference, guaranteeing zero lookahead bias.
    """
    if min_train < 30:
        raise ValueError("min_train must be >= 30.")
    if refit_every < 1:
        raise ValueError("refit_every must be >= 1.")

    clean = returns.dropna()
    n = len(clean)
    x = clean.to_numpy(dtype=float)

    stress_prob = np.full(n, np.nan, dtype=float)
    calm_vol_ann = np.full(n, np.nan, dtype=float)
    crisis_vol_ann = np.full(n, np.nan, dtype=float)
    expected_vol_ann = np.full(n, np.nan, dtype=float)
    hmm_var = np.full(n, np.nan, dtype=float)

    if n > min_train:
        params: GaussianHMM2State | None = None
        alpha_prev: np.ndarray | None = None

        for t in range(min_train, n):
            if params is None or (t - min_train) % refit_every == 0:
                params = _fit_gaussian_hmm_em(x[:t], max_iter=max_iter, init_params=params)
                alpha_prev = _forward_filter_last(x[:t], params)
            else:
                assert alpha_prev is not None
                alpha_prev = _forward_filter_step(alpha_prev, x[t - 1], params)

            pred = alpha_prev @ params.transmat
            p_crisis = float(np.clip(pred[1], 0.0, 1.0))
            p_calm = 1.0 - p_crisis

            stress_prob[t] = p_crisis
            calm_vol_ann[t] = float(params.stds[0] * np.sqrt(252.0))
            crisis_vol_ann[t] = float(params.stds[1] * np.sqrt(252.0))
            pred_var = (
                p_calm * (params.stds[0] ** 2)
                + p_crisis * (params.stds[1] ** 2)
                + p_calm * p_crisis * ((params.means[1] - params.means[0]) ** 2)
            )
            expected_vol_ann[t] = float(np.sqrt(max(pred_var, 0.0)) * np.sqrt(252.0))
            hmm_var[t] = _mixture_var_loss(p_crisis, params.means, params.stds, alpha=alpha)

    regime = np.where(
        np.isnan(stress_prob),
        "Warmup",
        np.where(stress_prob >= threshold, "Crisis / High-Vol", "Calm / Normal"),
    )

    out = pd.DataFrame(
        {
            "stress_prob": stress_prob,
            "calm_vol_ann": calm_vol_ann,
            "crisis_vol_ann": crisis_vol_ann,
            "expected_vol_ann": expected_vol_ann,
            f"hmm_var_{int(alpha * 100)}": hmm_var,
            "regime": regime,
        },
        index=clean.index,
    )
    return out.reindex(returns.index)


def compare_var_and_hmm_crises(
    returns: pd.Series,
    roll_var: pd.Series,
    hmm_df: pd.DataFrame,
    crisis_windows: dict[str, tuple[str, str]],
    alpha: float = 0.95,
    threshold: float = 0.50,
    var_spike_mult: float = 1.50,
    pre_window_days: int = 63,
) -> pd.DataFrame:
    """Compare rolling historical VaR vs causal HMM across historical crisis windows."""
    hmm_var_col = f"hmm_var_{int(alpha * 100)}"
    rows = []
    for name, (start, end) in crisis_windows.items():
        sub_ret = returns.loc[start:end].dropna()
        if sub_ret.empty:
            continue
        sub_var = roll_var.reindex(sub_ret.index)
        sub_hmm = hmm_df.reindex(sub_ret.index)

        # Pre-crisis baseline rolling VaR for measuring adaptation lag
        pre_var = roll_var.loc[:start].iloc[:-1].dropna().tail(pre_window_days)
        base_var = float(pre_var.median()) if not pre_var.empty else float("nan")

        var_breaches = (-sub_ret) > sub_var
        valid_var = var_breaches[sub_var.notna()]
        var_breach_rate = float(valid_var.mean()) if not valid_var.empty else float("nan")

        breach_positions = np.flatnonzero(var_breaches.fillna(False).to_numpy())
        var_first_breach_day = int(breach_positions[0]) if breach_positions.size > 0 else None

        if np.isfinite(base_var) and base_var > 0:
            spike_mask = (sub_var >= base_var * var_spike_mult).fillna(False).to_numpy()
            spike_pos = np.flatnonzero(spike_mask)
            var_spike_lag_days = int(spike_pos[0]) if spike_pos.size > 0 else None
        else:
            var_spike_lag_days = None

        hmm_stress = sub_hmm["stress_prob"]
        alert_mask = (hmm_stress >= threshold).fillna(False).to_numpy()
        alert_pos = np.flatnonzero(alert_mask)
        hmm_first_alert_day = int(alert_pos[0]) if alert_pos.size > 0 else None
        valid_stress = hmm_stress.dropna()
        hmm_crisis_share = (
            float((valid_stress >= threshold).mean()) if not valid_stress.empty else float("nan")
        )

        if hmm_var_col in sub_hmm.columns:
            sub_hvar = sub_hmm[hmm_var_col]
            hvar_valid = ((-sub_ret) > sub_hvar)[sub_hvar.notna()]
            hmm_var_breach_rate = float(hvar_valid.mean()) if not hvar_valid.empty else float("nan")
        else:
            hmm_var_breach_rate = float("nan")

        rows.append(
            {
                "scenario": name,
                "start": start,
                "end": end,
                "days": int(len(sub_ret)),
                "var_breach_rate": var_breach_rate,
                "hmm_var_breach_rate": hmm_var_breach_rate,
                "var_first_breach_day": var_first_breach_day,
                "var_spike_lag_days": var_spike_lag_days,
                "hmm_first_alert_day": hmm_first_alert_day,
                "hmm_crisis_share": hmm_crisis_share,
            }
        )
    return pd.DataFrame(rows)
