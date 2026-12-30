# Multi-Asset Risk Studio

[![CI](https://github.com/haokunli-student/multi-asset-risk-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/haokunli-student/multi-asset-risk-studio/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An interactive multi-asset portfolio risk, **strictly causal market-regime detection**, and historical crisis stress-testing platform built in Python and Streamlit. All regime inference and VaR forecasts enforce strict no-lookahead causality (verified by automated invariant tests on `main` via GitHub Actions).

## Visual Highlights (Real Public ETF Data, 2007–2026)

![Regime-Shaded Equity Curve and Drawdown](assets/equity_drawdown_regimes.png)

![Rolling Historical VaR vs Causal HMM Mixture VaR and Breach Scatter](assets/var_breaches_hmm.png)

## What It Solves
Standard rolling historical VaR reacts slowly when markets transition from calm trends to crisis volatility, producing clustered tail breaches. **Multi-Asset Risk Studio** provides:
- **Strictly causal pure-NumPy 2-state Gaussian HMM** (expanding-window scaled Baum-Welch EM with quarterly refits + strictly forward one-step-ahead filtering `P(S_t = Crisis | r_{0:t-1})`, zero backward smoothing at inference).
- **Direct crisis benchmark** comparing Traditional Rolling 60D Historical VaR vs. Causal HMM regime-switch warnings and mixture VaR across **2008 GFC**, **2020 COVID-19 Crash**, and **2022 Inflation & Rate Shock**.
- **Interactive Streamlit dashboard** with preset & custom ETF weight sliders, regime-shaded equity/drawdown curves, rolling VaR breach scatter plots, and a 4-portfolio crisis comparison table.
- **Automated mathematical & causality invariants** (`CVaR >= VaR`, simplex weights, min-variance optimality vs. equal weight, prefix-invariance of HMM states and VaR under future shocks).

## Measured Empirical Results (2007-01-04 to 2026-12-29)

All figures below were generated locally using adjusted daily ETF returns via `yfinance` (**5,028 trading days**).

### 1. Rolling 60D Historical VaR vs. Causal 2-State Gaussian HMM (Classic 60/40)
- **Full-sample 95% VaR calibration (target breach rate = 5.00%)**: Rolling 60D Historical VaR = **6.72%**, Causal HMM Mixture VaR = **5.05%** (**~1.65s** runtime for 5,028 days in pure NumPy).

| Crisis Window | Days | Roll 60D VaR Breach | HMM Mix. VaR Breach | Roll VaR +50% Lag (d) | HMM First Alert Day | HMM Crisis Share |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2008 GFC (`2008-09-01` – `2009-03-09`) | 130 | 12.31% | 23.08% | 12 | **0** | 89.2% |
| 2020 COVID Crash (`2020-02-19` – `2020-03-23`) | 24 | 45.83% | **29.17%** | 4 | 4 | 83.3% |
| 2022 Rate Shock (`2022-01-03` – `2022-10-12`) | 196 | 9.18% | **6.12%** | 28 | **3** | 83.7% |

*(Same benchmark on standalone `SPY`: full-sample breach rate **6.92%** Rolling VaR vs. **5.30%** Causal HMM Mixture VaR.)*

### 2. Four-Portfolio Horizontal Comparison Across Historical Crises
`Min-Variance` and `Inverse-Vol` weights are fitted strictly on the initial **252 trading days (2007 pre-GFC window)** with zero lookahead into 2008/2020/2022:
- **60/40**: `SPY 60.0% / IEF 40.0%`
- **All-Weather**: `SPY 30.0% / TLT 40.0% / IEF 15.0% / GLD 7.5% / DBC 7.5%`
- **Min-Variance**: `SPY 19.7% / IEF 74.3% / DBC 6.0%`
- **Inverse-Vol**: `SPY 14.2% / TLT 22.8% / IEF 37.6% / GLD 12.6% / DBC 12.8%`

| Portfolio | Ann. Ret | Ann. Vol | Sharpe* | Max DD | 2008 GFC Ret | 2008 MaxDD | 2020 COVID Ret | 2020 MaxDD | 2022 Rates Ret | 2022 MaxDD |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **60/40** | **8.89%** | 11.25% | 0.79 | -31.39% | -27.20% | -27.12% | -18.91% | -19.13% | -20.53% | -20.51% |
| **All-Weather** | 6.83% | 8.33% | 0.82 | -23.37% | -12.87% | -13.47% | -6.80% | -13.36% | -21.38% | -20.65% |
| **Min-Variance** | 5.16% | **5.65%** | **0.91** | **-16.93%** | -8.21% | **-9.55%** | -4.40% | **-7.59%** | **-15.44%** | **-15.59%** |
| **Inverse-Vol** | 5.67% | 7.23% | 0.78 | -18.58% | **-7.61%** | -10.79% | **-3.59%** | -10.73% | -15.49% | -17.58% |

*\*Sharpe computed with `Rf = 0%` for clean cross-strategy comparison.*

## Limitations & Modeling Notes
1. **Early-sample HMM variance adaptation (2008 GFC)**: By September 2008, the expanding window held ~1.6 years of pre-Lehman data (2007–Aug 2008). The HMM immediately flagged the Crisis regime (**day 0**, 89.2% crisis share), yet its fitted crisis-state volatility underestimated unprecedented -5.6% GFC shocks until later quarterly refits absorbed them — explaining the higher 2008 mixture-VaR breach rate (23.08% vs. 12.31%) before dramatically outperforming in 2020 (29.17% vs. 45.83%) and 2022 (6.12% vs. 9.18%).
2. **Gaussian emission assumption**: Real equity/bond returns exhibit excess kurtosis and crash skewness; a Student-t HMM or EVT tail overlay would further tighten 99% tail calibration.
3. **Static weights & frictionless returns**: Portfolio benchmarks use constant weights with zero transaction costs, management fees, or tax drag; `Min-Variance` / `Inverse-Vol` are fitted once on 2007 rather than rebalanced periodically.
4. **Data availability**: `BIL` (cash proxy) starts in May 2007 (101 leading NaNs); the 4-portfolio comparison therefore uses the 5-ETF core universe (`SPY`, `TLT`, `IEF`, `GLD`, `DBC`) with full 2007–2026 coverage.

## Architecture
- `app.py`: Interactive Streamlit dashboard (preset/custom weight sliders, regime model switch, KPI strip, crisis comparison tables, tearsheet download).
- `src/charts.py`: Reusable Plotly chart builders (regime-shaded equity/drawdown, VaR breach scatter & causal stress probability).
- `src/data.py`: Public ETF loader (`SPY`, `QQQ`, `TLT`, `IEF`, `GLD`, `DBC`, `BIL`) with gitignored local parquet cache and deterministic synthetic fallback for offline/CI runs.
- `src/regime.py`: Strictly causal vol-ratio baseline, pure-NumPy expanding-window 2-state Gaussian HMM (scaled EM + forward filter + mixture VaR), and crisis response comparator.
- `src/risk_engine.py`: Historical & Parametric VaR/CVaR, lagged rolling VaR & exceedance rate, Monte Carlo tail risk, performance summary.
- `src/optimizer.py`: Equal Weight, Inverse Volatility, and annualized-covariance SLSQP Min-Variance optimizers.
- `src/stress_test.py`: Historical crisis replay windows (2008, 2020, 2022).
- `src/report.py`: Automated Markdown risk tearsheet generator.
- `tests/test_risk_invariants.py`: Mathematical & anti-lookahead unit tests (`CVaR >= VaR`, simplex & min-var optimality, HMM & rolling VaR prefix invariance).
- `.github/workflows/ci.yml`: Automated Python 3.11 CI running `pytest -q` on push/PR to `main`.

## Quickstart
```bash
git clone https://github.com/haokunli-student/multi-asset-risk-studio.git
cd multi-asset-risk-studio
python -m venv .venv
# Windows: .\.venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Run mathematical & causality invariant tests
pytest -q

# Launch interactive dashboard (uses yfinance + local data/ cache; falls back to synthetic offline)
streamlit run app.py
```

## Disclaimer
For research, education, and risk-modeling demonstration only. Not investment advice.
