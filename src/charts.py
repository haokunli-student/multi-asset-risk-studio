"""Reusable Plotly chart builders for Multi-Asset Risk Studio."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def _contiguous_crisis_spans(
    regime_series: pd.Series, label: str = "Crisis / High-Vol"
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Collapse contiguous crisis flags into (start, end) spans for fast shading."""
    flag = (regime_series == label).fillna(False)
    if not flag.any():
        return []
    values = flag.to_numpy(dtype=bool)
    idx = flag.index
    spans: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    start_pos: int | None = None
    for i, is_crisis in enumerate(values):
        if is_crisis and start_pos is None:
            start_pos = i
        elif not is_crisis and start_pos is not None:
            spans.append((idx[start_pos], idx[i - 1]))
            start_pos = None
    if start_pos is not None:
        spans.append((idx[start_pos], idx[-1]))
    return spans


def build_equity_drawdown_figure(
    returns: pd.Series,
    regime_df: pd.DataFrame,
    portfolio_name: str,
    model_label: str,
    crisis_windows: dict[str, tuple[str, str]] | None = None,
) -> go.Figure:
    """Build regime-shaded cumulative equity curve and underwater drawdown chart."""
    clean = returns.dropna()
    equity = (1.0 + clean).cumprod()
    drawdown = equity / equity.cummax() - 1.0

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.65, 0.35],
        subplot_titles=(
            f"Cumulative Equity (Growth of $1) — {portfolio_name}",
            "Underwater Drawdown (%)",
        ),
    )

    spans = _contiguous_crisis_spans(regime_df["regime"].reindex(clean.index))
    for start, end in spans:
        x0 = start.strftime("%Y-%m-%d")
        x1 = end.strftime("%Y-%m-%d")
        fig.add_shape(
            type="rect",
            xref="x",
            yref="y domain",
            x0=x0,
            x1=x1,
            y0=0.0,
            y1=1.0,
            fillcolor="rgba(220, 38, 38, 0.14)",
            line_width=0,
            layer="below",
        )
        fig.add_shape(
            type="rect",
            xref="x2",
            yref="y2 domain",
            x0=x0,
            x1=x1,
            y0=0.0,
            y1=1.0,
            fillcolor="rgba(220, 38, 38, 0.12)",
            line_width=0,
            layer="below",
        )

    # Legend swatch for crisis regime shading
    fig.add_trace(
        go.Scatter(
            x=[clean.index[0]],
            y=[None],
            mode="markers",
            marker=dict(size=10, color="rgba(220, 38, 38, 0.35)", symbol="square"),
            name=f"Crisis Regime ({model_label})",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=equity.index,
            y=equity.values,
            name="Portfolio Equity",
            line=dict(color="#1D4ED8", width=2.0),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=drawdown.index,
            y=drawdown.values * 100.0,
            name="Drawdown (%)",
            line=dict(color="#B91C1C", width=1.4),
            fill="tozeroy",
            fillcolor="rgba(185, 28, 28, 0.18)",
        ),
        row=2,
        col=1,
    )

    if crisis_windows:
        short_labels = {
            "2008 Global Financial Crisis": "2008 GFC",
            "2020 COVID-19 Crash": "2020 COVID",
            "2022 Inflation & Rate Shock": "2022 Rates",
        }
        for name, (s, e) in crisis_windows.items():
            mid = pd.Timestamp(s) + (pd.Timestamp(e) - pd.Timestamp(s)) / 2
            if equity.index.min() <= mid <= equity.index.max():
                fig.add_annotation(
                    x=mid.strftime("%Y-%m-%d"),
                    y=0.96,
                    xref="x",
                    yref="y domain",
                    text=short_labels.get(name, name[:10]),
                    showarrow=False,
                    font=dict(size=11, color="#7F1D1D"),
                    bgcolor="rgba(255,255,255,0.85)",
                    bordercolor="rgba(185,28,28,0.28)",
                    borderwidth=1,
                    borderpad=3,
                )

    fig.update_yaxes(title_text="Equity ($)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", ticksuffix="%", row=2, col=1)
    fig.update_layout(
        template="plotly_white",
        height=585,
        margin=dict(l=55, r=25, t=82, b=38),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1.0),
        hovermode="x unified",
    )
    return fig


def build_var_breach_figure(
    returns: pd.Series,
    roll_var: pd.Series,
    regime_df: pd.DataFrame,
    alpha: float = 0.95,
    threshold: float = 0.50,
    hmm_var_col: str | None = None,
) -> go.Figure:
    """Build daily loss, rolling VaR, optional HMM VaR, breach scatter, and stress probability."""
    clean = returns.dropna()
    losses = (-clean) * 100.0
    rv = roll_var.reindex(clean.index) * 100.0
    breach_mask = (losses > rv) & rv.notna()

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.65, 0.35],
        subplot_titles=(
            f"Daily Loss vs. Rolling Historical VaR ({alpha:.0%}) & Breaches",
            "Causal Stress Probability P(Crisis | r_t-1)",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=losses.index,
            y=losses.values,
            name="Daily Loss (-r_t)",
            mode="lines",
            line=dict(color="rgba(100, 116, 139, 0.45)", width=0.9),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=rv.index,
            y=rv.values,
            name=f"Rolling Hist. VaR ({alpha:.0%})",
            line=dict(color="#1D4ED8", width=1.8),
        ),
        row=1,
        col=1,
    )
    if hmm_var_col and hmm_var_col in regime_df.columns:
        hv = regime_df[hmm_var_col].reindex(clean.index) * 100.0
        fig.add_trace(
            go.Scatter(
                x=hv.index,
                y=hv.values,
                name=f"Causal HMM Mix. VaR ({alpha:.0%})",
                line=dict(color="#0F766E", width=1.6, dash="dash"),
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=losses.index[breach_mask],
            y=losses.values[breach_mask],
            mode="markers",
            name=f"VaR Breach (n={int(breach_mask.sum())})",
            marker=dict(color="#DC2626", size=5.5, symbol="circle", line=dict(width=0.4, color="white")),
        ),
        row=1,
        col=1,
    )

    sp = regime_df["stress_prob"].reindex(clean.index)
    fig.add_trace(
        go.Scatter(
            x=sp.index,
            y=sp.values,
            name="Stress Probability",
            line=dict(color="#B45309", width=1.4),
            fill="tozeroy",
            fillcolor="rgba(217, 119, 6, 0.16)",
        ),
        row=2,
        col=1,
    )
    fig.add_shape(
        type="line",
        xref="x2 domain",
        yref="y2",
        x0=0.0,
        x1=1.0,
        y0=threshold,
        y1=threshold,
        line=dict(color="#991B1B", width=1.5, dash="dot"),
    )
    fig.add_annotation(
        x=0.01,
        y=threshold,
        xref="x2 domain",
        yref="y2",
        xanchor="left",
        yanchor="bottom",
        yshift=4,
        text=f"Threshold {threshold:.2f}",
        showarrow=False,
        font=dict(size=10.5, color="#991B1B"),
        bgcolor="rgba(255,255,255,0.88)",
        borderpad=2,
    )

    finite_losses = losses.to_numpy(dtype=float)
    y_min = max(float(np.nanpercentile(finite_losses, 0.5)) - 0.5, -6.0)
    y_max = float(np.nanmax(finite_losses)) * 1.08
    fig.update_yaxes(title_text="Daily Loss (%)", ticksuffix="%", range=[y_min, y_max], row=1, col=1)
    fig.update_yaxes(title_text="P(Crisis)", range=[0.0, 1.06], row=2, col=1)
    fig.update_layout(
        template="plotly_white",
        height=585,
        margin=dict(l=55, r=25, t=82, b=38),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1.0),
        hovermode="x unified",
    )
    return fig
