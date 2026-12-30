"""Historical crisis stress-test windows and scenario replay."""

import pandas as pd
from src.risk_engine import performance_summary

CRISIS_WINDOWS: dict[str, tuple[str, str]] = {
    "2008 Global Financial Crisis": ("2008-09-01", "2009-03-09"),
    "2020 COVID-19 Crash": ("2020-02-19", "2020-03-23"),
    "2022 Inflation & Rate Shock": ("2022-01-03", "2022-10-12"),
}


def run_historical_stress_tests(portfolio_returns: pd.Series) -> pd.DataFrame:
    """Evaluate cumulative return, drawdown, and tail risk across historical crises."""
    rows = []
    for name, (start, end) in CRISIS_WINDOWS.items():
        sub = portfolio_returns.loc[start:end].dropna()
        if sub.empty:
            continue
        cum_ret = float((1.0 + sub).prod() - 1.0)
        stats = performance_summary(sub)
        rows.append(
            {
                "scenario": name,
                "start": start,
                "end": end,
                "days": int(len(sub)),
                "cum_return": cum_ret,
                "max_drawdown": stats["max_drawdown"],
                "worst_day": float(sub.min()),
                "var_95": stats["var_95"],
                "cvar_95": stats["cvar_95"],
            }
        )
    return pd.DataFrame(rows)
