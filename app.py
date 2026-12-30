"""Streamlit interactive dashboard for Multi-Asset Risk Studio."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.charts import build_equity_drawdown_figure, build_var_breach_figure
from src.data import (
    DEFAULT_TICKERS,
    PRESET_PORTFOLIOS,
    fetch_etf_returns,
    generate_synthetic_returns,
)
from src.optimizer import inverse_volatility_weights, min_variance_weights
from src.regime import (
    compare_var_and_hmm_crises,
    detect_hmm_regimes_causal,
    detect_vol_regimes_causal,
)
from src.report import render_markdown_tearsheet
from src.risk_engine import (
    compute_portfolio_returns,
    exceedance_rate,
    monte_carlo_var_cvar,
    performance_summary,
    rolling_historical_var,
)
from src.stress_test import CRISIS_WINDOWS, run_historical_stress_tests

st.set_page_config(page_title="Multi-Asset Risk Studio", layout="wide")
st.title("Multi-Asset Risk & Crisis Stress-Testing Studio")
st.caption(
    "Strictly causal 2-state Gaussian HMM regime detection, rolling VaR backtesting, "
    "and 2008 / 2020 / 2022 historical crisis stress testing (2007–2026)."
)

CORE_COMPARISON_TICKERS = ["SPY", "TLT", "IEF", "GLD", "DBC"]
ALL_TICKERS = list(DEFAULT_TICKERS.keys())


@st.cache_data(ttl=3600, show_spinner=False)
def load_market_data(mode: str, tickers: tuple[str, ...]) -> tuple[pd.DataFrame, str]:
    if mode.startswith("Live"):
        try:
            df = fetch_etf_returns(list(tickers), start="2007-01-01")
            return df, "live"
        except Exception as exc:
            return generate_synthetic_returns(list(tickers), n_days=1260), f"fallback ({exc})"
    return generate_synthetic_returns(list(tickers), n_days=1260), "synthetic"


@st.cache_data(show_spinner=False)
def run_hmm_cached(
    port_ret: pd.Series, alpha: float, threshold: float, refit_every: int = 63
) -> pd.DataFrame:
    return detect_hmm_regimes_causal(
        port_ret, min_train=252, refit_every=refit_every, threshold=threshold, alpha=alpha
    )


def build_four_portfolio_comparison(asset_returns: pd.DataFrame) -> pd.DataFrame:
    """Compare 60/40, All-Weather, Min-Variance, and Inverse-Vol across full sample & crises."""
    cols = [c for c in CORE_COMPARISON_TICKERS if c in asset_returns.columns]
    core_df = asset_returns[cols].dropna()
    if len(core_df) < 252:
        return pd.DataFrame()

    # Fit optimizer weights strictly on the initial 252-day window (pre-GFC when using 2007+ data).
    init_window = core_df.iloc[:252]
    portfolios: dict[str, dict[str, float]] = {
        "60/40": PRESET_PORTFOLIOS["Classic 60/40"],
        "All-Weather": PRESET_PORTFOLIOS["All-Weather Proxy"],
        "Min-Variance": min_variance_weights(init_window, lookback=252),
        "Inverse-Vol": inverse_volatility_weights(init_window, lookback=252),
    }

    rows = []
    for name, w in portfolios.items():
        r = compute_portfolio_returns(core_df, w)
        summary = performance_summary(r)
        stress = run_historical_stress_tests(r).set_index("scenario")
        row: dict[str, object] = {
            "Portfolio": name,
            "Ann. Return": summary["ann_return"],
            "Ann. Vol": summary["ann_vol"],
            "Sharpe": summary["sharpe"],
            "Max DD": summary["max_drawdown"],
        }
        for scenario, short in [
            ("2008 Global Financial Crisis", "2008 GFC"),
            ("2020 COVID-19 Crash", "2020 COVID"),
            ("2022 Inflation & Rate Shock", "2022 Rates"),
        ]:
            if scenario in stress.index:
                row[f"{short} Ret"] = stress.loc[scenario, "cum_return"]
                row[f"{short} MaxDD"] = stress.loc[scenario, "max_drawdown"]
        rows.append(row)
    return pd.DataFrame(rows)


with st.sidebar:
    st.header("Configuration")
    data_mode = st.radio(
        "Data Source",
        ["Live Public ETFs (yfinance)", "Offline Synthetic Demo"],
        index=0,
    )
    preset_options = list(PRESET_PORTFOLIOS.keys()) + ["Custom Weights"]
    preset_name = st.selectbox("Portfolio Preset", preset_options, index=0)

    if preset_name == "Custom Weights":
        st.subheader("Custom ETF Weights")
        raw_weights = {}
        defaults = PRESET_PORTFOLIOS["Classic 60/40"]
        for t in ALL_TICKERS:
            raw_weights[t] = st.slider(
                f"{t} — {DEFAULT_TICKERS[t].split('(')[0].strip()}",
                min_value=0.0,
                max_value=1.0,
                value=float(defaults.get(t, 0.0)),
                step=0.05,
            )
        total_w = sum(raw_weights.values())
        if total_w <= 0:
            st.warning("All weights are zero; defaulting to 100% SPY.")
            weights = {"SPY": 1.0}
        else:
            weights = {k: v / total_w for k, v in raw_weights.items() if v > 0}
        st.caption("Normalized: " + ", ".join(f"{k} {v:.0%}" for k, v in weights.items()))
    else:
        weights = PRESET_PORTFOLIOS[preset_name]

    st.divider()
    regime_model = st.radio(
        "Regime Model",
        ["Causal 2-State Gaussian HMM", "Vol-Ratio Baseline"],
        index=0,
    )
    alpha = st.slider("VaR / CVaR Confidence", min_value=0.90, max_value=0.99, value=0.95, step=0.01)
    window = st.slider("Rolling VaR Window (days)", min_value=20, max_value=252, value=60, step=10)
    stress_threshold = st.slider(
        "Crisis Alert Threshold P(Crisis)", min_value=0.30, max_value=0.80, value=0.50, step=0.05
    )

asset_returns, data_status = load_market_data(data_mode, tuple(ALL_TICKERS))
if data_status.startswith("fallback"):
    st.warning(f"Live ETF fetch failed ({data_status}); showing offline synthetic demo data.")

port_ret = compute_portfolio_returns(asset_returns, weights)
summary = performance_summary(port_ret)
roll_var = rolling_historical_var(port_ret, window=window, alpha=alpha)
breach_rate = exceedance_rate(port_ret, roll_var)
mc_var, mc_cvar = monte_carlo_var_cvar(port_ret, alpha=alpha, horizon_days=10)

hmm_df = run_hmm_cached(port_ret, alpha=alpha, threshold=stress_threshold)
hmm_var_col = f"hmm_var_{int(alpha * 100)}"
hmm_breach_rate = exceedance_rate(port_ret, hmm_df[hmm_var_col])
if regime_model.startswith("Causal"):
    active_regimes = hmm_df
    model_short = "HMM"
else:
    active_regimes = detect_vol_regimes_causal(port_ret)
    model_short = "Vol-Ratio"

stress_df = run_historical_stress_tests(port_ret)
date_span = f"{port_ret.index.min().strftime('%Y-%m-%d')} to {port_ret.index.max().strftime('%Y-%m-%d')}"
st.caption(f"Sample: **{date_span}** ({len(port_ret):,} trading days) | Weights: " + ", ".join(f"{k} {v:.1%}" for k, v in weights.items()))

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Ann. Return", f"{summary['ann_return']:.2%}")
c2.metric("Ann. Volatility", f"{summary['ann_vol']:.2%}")
c3.metric("Sharpe Ratio", f"{summary['sharpe']:.2f}")
c4.metric("Max Drawdown", f"{summary['max_drawdown']:.2%}")
c5.metric(f"Rolling VaR Breach (tgt {1 - alpha:.0%})", f"{breach_rate:.2%}")
c6.metric(f"HMM VaR Breach (tgt {1 - alpha:.0%})", f"{hmm_breach_rate:.2%}")

fig_eq = build_equity_drawdown_figure(
    port_ret,
    active_regimes,
    portfolio_name=preset_name,
    model_label=model_short,
    crisis_windows=CRISIS_WINDOWS,
)
st.plotly_chart(fig_eq, width="stretch")

fig_var = build_var_breach_figure(
    port_ret,
    roll_var,
    active_regimes,
    alpha=alpha,
    threshold=stress_threshold,
    hmm_var_col=hmm_var_col if regime_model.startswith("Causal") else None,
)
st.plotly_chart(fig_var, width="stretch")

col_left, col_right = st.columns(2)
with col_left:
    st.subheader("Rolling VaR vs. Causal HMM (Crisis Response)")
    comp_df = compare_var_and_hmm_crises(
        port_ret, roll_var, hmm_df, CRISIS_WINDOWS, alpha=alpha, threshold=stress_threshold
    )
    if not comp_df.empty:
        disp = comp_df.copy()
        disp["var_breach_rate"] = disp["var_breach_rate"].map(lambda x: f"{x:.2%}")
        disp["hmm_var_breach_rate"] = disp["hmm_var_breach_rate"].map(lambda x: f"{x:.2%}")
        disp["hmm_crisis_share"] = disp["hmm_crisis_share"].map(lambda x: f"{x:.1%}")
        st.dataframe(
            disp[
                [
                    "scenario",
                    "days",
                    "var_breach_rate",
                    "hmm_var_breach_rate",
                    "var_spike_lag_days",
                    "hmm_first_alert_day",
                    "hmm_crisis_share",
                ]
            ].rename(
                columns={
                    "scenario": "Crisis Window",
                    "days": "Days",
                    "var_breach_rate": "Roll VaR Breach",
                    "hmm_var_breach_rate": "HMM VaR Breach",
                    "var_spike_lag_days": "VaR +50% Lag (d)",
                    "hmm_first_alert_day": "HMM Alert Day",
                    "hmm_crisis_share": "HMM Crisis %",
                }
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Selected sample does not overlap 2008/2020/2022 historical crisis windows.")

with col_right:
    st.subheader("Selected Portfolio Stress Diagnostics")
    if not stress_df.empty:
        sdisp = stress_df.copy()
        for col in ("cum_return", "max_drawdown", "worst_day", "var_95", "cvar_95"):
            sdisp[col] = sdisp[col].map(lambda x: f"{x:.2%}")
        st.dataframe(
            sdisp[
                ["scenario", "cum_return", "max_drawdown", "worst_day", "var_95", "cvar_95"]
            ].rename(
                columns={
                    "scenario": "Crisis Window",
                    "cum_return": "Cum. Return",
                    "max_drawdown": "Max DD",
                    "worst_day": "Worst Day",
                    "var_95": "VaR 95%",
                    "cvar_95": "CVaR 95%",
                }
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info(f"10D Monte Carlo VaR ({alpha:.0%}): {mc_var:.2%} | CVaR: {mc_cvar:.2%}")

st.subheader("4-Portfolio Comparison Across Historical Crises")
st.caption(
    "Min-Variance and Inverse-Vol weights are fitted strictly on the initial 252 trading days "
    "(2007 pre-GFC window under live data) to prevent lookahead into crisis periods."
)
four_df = build_four_portfolio_comparison(asset_returns)
if not four_df.empty:
    fdisp = four_df.copy()
    for col in fdisp.columns:
        if col == "Portfolio":
            continue
        if col == "Sharpe":
            fdisp[col] = fdisp[col].map(lambda x: f"{x:.2f}")
        else:
            fdisp[col] = fdisp[col].map(lambda x: f"{x:.2%}")
    st.dataframe(fdisp, width="stretch", hide_index=True)

tearsheet_md = render_markdown_tearsheet(preset_name, weights, summary, stress_df)
st.download_button(
    label="Download Markdown Risk Tearsheet",
    data=tearsheet_md,
    file_name=f"tearsheet_{preset_name.lower().replace(' ', '_')}.md",
    mime="text/markdown",
)
