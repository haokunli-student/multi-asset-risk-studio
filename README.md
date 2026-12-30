# Multi-Asset Risk Studio

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An interactive multi-asset portfolio risk, market-regime detection, and historical crisis stress-testing platform built for transparent portfolio diagnostics.

## What It Solves
Standard rolling VaR reacts slowly when markets shift from calm trends to crisis volatility. **Multi-Asset Risk Studio** lets users build or select multi-asset ETF portfolios (e.g., 60/40, All-Weather, Tech-Heavy), compare **Historical / Parametric VaR & CVaR**, **Monte Carlo tail risk**, and **regime-aware volatility stress**, and replay real historical stress windows (**2008 GFC**, **2020 COVID Crash**, **2022 Rate-Hike Shock**).

## Architecture
- `app.py`: Interactive Streamlit dashboard (portfolio builder, regime timeline, crisis replay, one-click risk report).
- `src/data.py`: Public ETF data loader (`SPY`, `QQQ`, `TLT`, `IEF`, `GLD`, `DBC`, `BIL`) with local caching and deterministic synthetic fallback for offline/CI runs.
- `src/risk_engine.py`: Historical & Parametric VaR/CVaR, rolling VaR exceedance backtest, and Monte Carlo tail simulation.
- `src/regime.py`: Strictly causal / lagged regime detector (baseline vol-regime + extension point for pure-NumPy Gaussian HMM).
- `src/optimizer.py`: Portfolio construction benchmarks (`Equal Weight`, `Inverse Volatility / Risk Parity`, `Min Variance`).
- `src/stress_test.py`: Historical crisis window replay (2008, 2020, 2022) and scenario diagnostics.
- `src/report.py`: Automated Markdown portfolio risk tearsheet generator.
- `tests/test_risk_invariants.py`: Unit tests enforcing mathematical & risk invariants (`CVaR >= VaR`, weight simplex, no lookahead).

## Quickstart
```bash
git clone https://github.com/haokunli-student/multi-asset-risk-studio.git
cd multi-asset-risk-studio
python -m venv .venv
# Windows: .\.venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Run invariant tests
pytest -q

# Launch interactive dashboard
streamlit run app.py
```

## Disclaimer
For research, education, and risk-modeling demonstration only. Not investment advice.
