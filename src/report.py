"""Automated Markdown risk tearsheet generator."""

from pathlib import Path
import pandas as pd


def render_markdown_tearsheet(
    portfolio_name: str,
    weights: dict[str, float],
    summary: dict[str, float],
    stress_df: pd.DataFrame,
    out_path: Path | None = None,
) -> str:
    """Render a concise Markdown portfolio risk tearsheet."""
    weight_str = ", ".join(f"{k}: {v:.1%}" for k, v in weights.items())
    lines = [
        f"# Portfolio Risk Tearsheet — {portfolio_name}",
        "",
        f"**Weights:** {weight_str}",
        "",
        "## Core Metrics",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Annualized Return | {summary['ann_return']:.2%} |",
        f"| Annualized Volatility | {summary['ann_vol']:.2%} |",
        f"| Sharpe Ratio | {summary['sharpe']:.2f} |",
        f"| Max Drawdown | {summary['max_drawdown']:.2%} |",
        f"| Daily 95% Historical VaR | {summary['var_95']:.2%} |",
        f"| Daily 95% Historical CVaR | {summary['cvar_95']:.2%} |",
        "",
    ]
    if not stress_df.empty:
        lines.append("## Historical Crisis Stress Tests")
        lines.append("| Scenario | Cum. Return | Max DD | Worst Day | 95% CVaR |")
        lines.append("| :--- | ---: | ---: | ---: | ---: |")
        for _, row in stress_df.iterrows():
            lines.append(
                f"| {row['scenario']} | {row['cum_return']:.2%} | {row['max_drawdown']:.2%} "
                f"| {row['worst_day']:.2%} | {row['cvar_95']:.2%} |"
            )
    text = "\n".join(lines) + "\n"
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
    return text
