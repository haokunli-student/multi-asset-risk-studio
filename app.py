"""Streamlit interactive dashboard for Multi-Asset Risk Studio."""

import plotly.graph_objects as go
import streamlit as st

from src.data import PRESET_PORTFOLIOS, fetch_etf_returns, generate_synthetic_returns
from src.regime import detect_vol_regimes_causal
from src.report import render_markdown_tearsheet
from src.risk_engine import (
    compute_portfolio_returns,
    exceedance_rate,
    monte_carlo_var_cvar,
    performance_summary,
    rolling_historical_var,
)
from src.stress_test import run_historical_stress_tests

st.set_page_config(page_title="Multi-Asset Risk Studio", layout="wide")
st.title("Multi-Asset Risk & Crisis Stress-Testing Studio")

with st.sidebar:
    data_mode = st.radio("Data Source", ["Live Public ETFs (yfinance)", "Offline Synthetic Demo"], index=1)
    preset_name = st.selectbox("Portfolio Preset", list(PRESET_PORTFOLIOS.keys()))
    alpha = st.slider("VaR / CVaR Confidence", min_value=0.90, max_value=0.99, value=0.95, step=0.01)
    window = st.slider("Rolling VaR Window (days)", min_value=20, max_value=252, value=60, step=10)

weights = PRESET_PORTFOLIOS[preset_name]
tickers = list(weights.keys())

if data_mode.startswith("Live"):
    try:
        asset_returns = fetch_etf_returns(tickers)
    except Exception as exc:
        st.warning(f"Live fetch failed ({exc}); falling back to synthetic demo data.")
        asset_returns = generate_synthetic_returns(tickers)
else:
    asset_returns = generate_synthetic_returns(tickers)

port_ret = compute_portfolio_returns(asset_returns, weights)
summary = performance_summary(port_ret)
roll_var = rolling_historical_var(port_ret, window=window, alpha=alpha)
breach_rate = exceedance_rate(port_ret, roll_var)
mc_var, mc_cvar = monte_carlo_var_cvar(port_ret, alpha=alpha, horizon_days=10)
regimes = detect_vol_regimes_causal(port_ret)
stress_df = run_historical_stress_tests(port_ret)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Ann. Return", f"{summary['ann_return']:.2%}")
c2.metric("Ann. Volatility", f"{summary['ann_vol']:.2%}")
c3.metric("Max Drawdown", f"{summary['max_drawdown']:.2%}")
c4.metric(f"VaR Breach Rate (target {1 - alpha:.0%})", f"{breach_rate:.2%}")
c5.metric(f"10D MC CVaR ({alpha:.0%})", f"{mc_cvar:.2%}")

equity = (1.0 + port_ret).cumprod()
fig = go.Figure()
fig.add_trace(go.Scatter(x=equity.index, y=equity.values, name="Portfolio Equity"))
fig.update_layout(title=f"Cumulative Equity Curve — {preset_name}", height=360, margin=dict(l=20, r=20, t=40, b=20))
st.plotly_chart(fig, use_container_width=True)

if not stress_df.empty:
    st.subheader("Historical Crisis Stress Tests")
    st.dataframe(stress_df, use_container_width=True)

tearsheet_md = render_markdown_tearsheet(preset_name, weights, summary, stress_df)
st.download_button(
    label="Download Markdown Risk Tearsheet",
    data=tearsheet_md,
    file_name=f"tearsheet_{preset_name.lower().replace(' ', '_')}.md",
    mime="text/markdown",
)
