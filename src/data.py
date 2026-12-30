"""Public ETF data loader with local cache and deterministic synthetic fallback."""

from pathlib import Path
import numpy as np
import pandas as pd

DEFAULT_TICKERS: dict[str, str] = {
    "SPY": "US Equities (S&P 500)",
    "QQQ": "US Tech (Nasdaq 100)",
    "TLT": "US Long-Term Treasuries (20Y+)",
    "IEF": "US Intermediate Treasuries (7-10Y)",
    "GLD": "Gold",
    "DBC": "Broad Commodities",
    "BIL": "US T-Bills (Cash Proxy)",
}

PRESET_PORTFOLIOS: dict[str, dict[str, float]] = {
    "Classic 60/40": {"SPY": 0.60, "IEF": 0.40},
    "All-Weather Proxy": {"SPY": 0.30, "TLT": 0.40, "IEF": 0.15, "GLD": 0.075, "DBC": 0.075},
    "Tech-Heavy Growth": {"QQQ": 0.50, "SPY": 0.30, "TLT": 0.10, "GLD": 0.10},
    "Equal Weight Core": {"SPY": 0.20, "TLT": 0.20, "IEF": 0.20, "GLD": 0.20, "DBC": 0.20},
}


def generate_synthetic_returns(
    tickers: list[str] | None = None,
    n_days: int = 1260,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate deterministic multi-asset daily returns with a calm/crisis regime switch."""
    tickers = tickers or ["SPY", "TLT", "GLD", "DBC"]
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2026-10-30", periods=n_days)
    data = {}
    for idx, ticker in enumerate(tickers):
        vol = 0.008 + 0.002 * (idx % 3)
        r = rng.normal(loc=0.00025, scale=vol, size=n_days)
        crisis_start = n_days // 2
        r[crisis_start : crisis_start + 60] = rng.normal(
            loc=-0.0015 if idx == 0 else 0.0004,
            scale=vol * 2.5,
            size=60,
        )
        data[ticker] = r
    return pd.DataFrame(data, index=dates)


def fetch_etf_returns(
    tickers: list[str],
    start: str = "2007-01-01",
    end: str | None = None,
    cache_dir: Path = Path("data"),
    use_cache: bool = True,
) -> pd.DataFrame:
    """Download adjusted daily returns via yfinance and cache locally."""
    cache_path = cache_dir / "etf_daily_returns.parquet"
    if use_cache and cache_path.exists():
        cached = pd.read_parquet(cache_path)
        if all(t in cached.columns for t in tickers):
            sub = cached[tickers]
            if start is not None:
                sub = sub.loc[start:]
            if end is not None:
                sub = sub.loc[:end]
            if not sub.empty:
                return sub

    import yfinance as yf

    cache_dir.mkdir(parents=True, exist_ok=True)
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if not isinstance(prices, pd.DataFrame):
        prices = prices.to_frame(name=tickers[0])
    returns = prices.pct_change().dropna(how="all")
    returns.to_parquet(cache_path)
    return returns
