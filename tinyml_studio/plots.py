from __future__ import annotations

import plotly.graph_objects as go

from .models import Result, pareto_front

COLORS = {
    "RandomForest": "#2a7de1",
    "ExtraTrees": "#e8833a",
    "GradientBoosting": "#2a9d6f",
    "SoftVoting(RF+ET+GB)": "#8e5bd6",
}


def pareto_figure(
    results: list[Result], budget: int | None, board: str, selected: Result | None
) -> go.Figure:
    fig = go.Figure()
    for fam in COLORS:
        rs = [r for r in results if r.family == fam]
        if not rs:
            continue
        fig.add_trace(
            go.Scatter(
                x=[r.flash_est / 1024 for r in rs],
                y=[r.accuracy for r in rs],
                mode="markers",
                name=fam,
                marker=dict(color=COLORS[fam], size=9),
                text=[r.label for r in rs],
                hovertemplate="%{text}<br>flash est %{x:.1f} KB<br>accuracy %{y:.4f}<extra></extra>",
            )
        )
    front = pareto_front(results)
    fig.add_trace(
        go.Scatter(
            x=[r.flash_est / 1024 for r in front],
            y=[r.accuracy for r in front],
            mode="lines",
            line=dict(color="#555", dash="dot", shape="hv"),
            name="Pareto front",
            hoverinfo="skip",
        )
    )
    if selected is not None:
        fig.add_trace(
            go.Scatter(
                x=[selected.flash_est / 1024],
                y=[selected.accuracy],
                mode="markers",
                name="selected",
                marker=dict(symbol="circle-open", size=18, color="#d62728", line=dict(width=3)),
            )
        )
    ys = [r.accuracy for r in results]
    if budget:
        lo, hi = min(ys), max(ys)
        pad = max((hi - lo) * 0.05, 0.005)
        fig.add_trace(
            go.Scatter(
                x=[budget / 1024] * 2,
                y=[lo - pad, hi + pad],
                mode="lines",
                line=dict(color="#d62728", width=2),
                name=f"{board.split(' (')[0]} flash limit",
                hovertemplate=f"{board}: %{{x:.0f}} KB<extra></extra>",
            )
        )
    fig.update_layout(
        xaxis_title="Estimated flash (KB, log scale)",
        yaxis_title="Held-out accuracy",
        xaxis_type="log",
        height=460,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", y=-0.2),
    )
    return fig


def confusion_figure(cm, classes: list[str]) -> go.Figure:
    fig = go.Figure(
        go.Heatmap(
            z=cm,
            x=classes,
            y=classes,
            colorscale="Blues",
            text=cm,
            texttemplate="%{text}",
            showscale=False,
            hovertemplate="true %{y}<br>pred %{x}: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis_title="Predicted",
        yaxis_title="True",
        yaxis_autorange="reversed",
        height=380,
        margin=dict(l=10, r=10, t=10, b=10),
    )
    return fig
