"""Causal market-regime detection (vol-regime baseline & pure-NumPy Gaussian HMM extension point)."""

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
