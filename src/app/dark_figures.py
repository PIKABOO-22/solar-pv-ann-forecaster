"""
Pixelated Solar Telemetry Plotly layout + Tab 3 diagnostic figures.

Display-only Plotly figures styled in the Solar Telemetry palette:
  - Card / paper surface: #1F2D3D
  - Plot canvas: #151E29
  - Borders / axes: #364B63
  - Solar Gold: #F5B041
  - Warm Amber: #E67E22
  - Sky Blue: #5DADE2
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PAPER = "#1F2D3D"
CANVAS = "#151E29"
GRID = "#26374A"
AXIS = "#364B63"
TEXT = "#F4F6F8"
MUTED = "#9FB3C8"
DIM = "#627D98"
GOLD = "#F5B041"
AMBER = "#E67E22"
SKY = "#5DADE2"
FONT = "Inter, sans-serif"


def apply_plotly_telemetry_layout(
    fig: go.Figure,
    title: str = "",
    height: int = 395,
    top: int = 86,
    hovermode: str = "x unified",
) -> go.Figure:
    """Apply clean pixel-slate styling with generous title/legend clearance."""
    title_cfg = (
        dict(
            text=title,
            x=0.0,
            xanchor="left",
            y=0.97,
            yanchor="top",
            font=dict(size=13.5, color=TEXT, family=FONT),
        )
        if title
        else None
    )
    fig.update_layout(
        title=title_cfg,
        paper_bgcolor=PAPER,
        plot_bgcolor=CANVAS,
        font=dict(color=TEXT, family=FONT, size=12),
        height=height,
        margin=dict(l=56, r=20, t=top, b=46),
        hovermode=hovermode,
        hoverlabel=dict(
            bgcolor=PAPER,
            bordercolor=AXIS,
            font=dict(color=TEXT, size=11.5, family=FONT),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
            font=dict(size=11.5, color=MUTED),
        ),
    )
    axis_style = dict(
        showgrid=True,
        gridcolor=GRID,
        gridwidth=1,
        showline=True,
        linecolor=AXIS,
        ticks="outside",
        tickcolor=AXIS,
        tickfont=dict(color=MUTED, size=11),
        zeroline=False,
        title_font=dict(size=11.5, color=MUTED),
    )
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(
        **{**axis_style, "zeroline": True, "zerolinecolor": AXIS, "zerolinewidth": 1}
    )
    return fig


def loss_curves_fig(histories: dict, winner_key: str) -> go.Figure:
    """Training vs. validation error curves for both neural network candidates."""
    specs = [
        ("SolarBrain_v1_compact", "Compact Network (5→16→16→1)"),
        ("SolarBrain_v2_wide", "Wide Network (5→64→32→16→1)"),
    ]
    titles = [f"{lbl}{'  ★ Selected' if key == winner_key else ''}" for key, lbl in specs]
    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.06,
        subplot_titles=titles,
    )

    for col, (key, _) in enumerate(specs, start=1):
        h = histories[key]
        epochs = np.arange(1, len(h["train_losses"]) + 1)
        first = col == 1
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=h["train_losses"],
                mode="lines",
                name="Training Error",
                line=dict(color=SKY, width=1.6),
                legendgroup="train",
                showlegend=first,
                hovertemplate="Epoch %{x} · Train MSE %{y:.5f}<extra></extra>",
            ),
            row=1,
            col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=h["val_losses"],
                mode="lines",
                name="Validation Error",
                line=dict(color=GOLD, width=2.0),
                legendgroup="val",
                showlegend=first,
                hovertemplate="Epoch %{x} · Val MSE %{y:.5f}<extra></extra>",
            ),
            row=1,
            col=col,
        )
        be, bv = int(h["best_epoch"]), float(h["best_val_mse_scaled"])
        fig.add_trace(
            go.Scatter(
                x=[be],
                y=[bv],
                mode="markers",
                name="Best Saved Checkpoint",
                marker=dict(
                    color=AMBER,
                    size=10,
                    symbol="diamond",
                    line=dict(color=TEXT, width=1.5),
                ),
                legendgroup="best",
                showlegend=first,
                hovertemplate=f"Best epoch {be} · Val MSE {bv:.5f}<extra></extra>",
            ),
            row=1,
            col=col,
        )

    apply_plotly_telemetry_layout(
        fig,
        title="Training Convergence (Log Scale)",
        height=430,
        top=118,
    )
    fig.update_layout(
        margin=dict(t=118, b=46, l=58, r=20),
        legend=dict(y=1.16, yanchor="bottom", x=0.0, xanchor="left"),
    )
    fig.update_yaxes(type="log", title_text="Scaled Error (MSE)", row=1, col=1)
    fig.update_yaxes(type="log", row=1, col=2)
    fig.update_xaxes(title_text="Training Epoch")
    fig.update_annotations(font=dict(size=12, color=TEXT, family=FONT), yshift=10)
    return fig


def forecast_fig(test_scored: pd.DataFrame) -> go.Figure:
    """5-day held-out unseen test overlay of actual vs. predicted solar power."""
    start = pd.to_datetime(test_scored["DATE_TIME"]).min().strftime("%b %d")
    end = pd.to_datetime(test_scored["DATE_TIME"]).max().strftime("%b %d, %Y")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=test_scored["DATE_TIME"],
            y=test_scored["AC_POWER"],
            mode="lines",
            name="Actual Power",
            line=dict(color=SKY, width=1.6, dash="dash"),
            hovertemplate="Actual: <b>%{y:,.1f} kW</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test_scored["DATE_TIME"],
            y=test_scored["PREDICTED_AC_POWER_KW"],
            mode="lines",
            name="Predicted Power",
            line=dict(color=GOLD, width=2.2),
            hovertemplate="Predicted: <b>%{y:,.1f} kW</b><extra></extra>",
        )
    )
    apply_plotly_telemetry_layout(
        fig,
        title=f"5-Day Unseen Forecast vs. Actual — Plant 1 ({start} – {end})",
        height=400,
        top=92,
    )
    fig.update_layout(legend=dict(y=1.03, yanchor="bottom", x=0.0, xanchor="left"))
    fig.update_xaxes(title_text="Date & Time")
    fig.update_yaxes(title_text="Plant Power (kW)")
    return fig


def residuals_fig(test_scored: pd.DataFrame, p2_scored: pd.DataFrame) -> go.Figure:
    """Error vs. sunlight, error vs. time of day, and Plant 2 fault error breakdown."""
    fig = make_subplots(
        rows=1,
        cols=3,
        horizontal_spacing=0.11,
        subplot_titles=(
            "Error vs. Sunlight",
            "Error by Time of Day",
            "Plant 2 Error by Inverter Status",
        ),
    )

    dt = pd.to_datetime(test_scored["DATE_TIME"])
    hour = (dt.dt.hour + dt.dt.minute / 60.0).to_numpy()
    irrad = test_scored["IRRADIATION"].to_numpy(dtype=float)
    resid = test_scored["RESIDUAL_KW"].to_numpy(dtype=float)
    ramp = np.abs(np.diff(irrad, prepend=irrad[0]))

    fig.add_trace(
        go.Scatter(
            x=irrad,
            y=resid,
            mode="markers",
            name="Forecast Error",
            marker=dict(
                size=6.5,
                color=ramp,
                colorscale=[[0.0, SKY], [0.55, GOLD], [1.0, AMBER]],
                colorbar=dict(
                    title=dict(text="Cloud Swing", side="top", font=dict(size=10, color=MUTED)),
                    orientation="h",
                    thickness=8,
                    len=0.25,
                    x=0.13,
                    xanchor="center",
                    y=-0.34,
                    yanchor="top",
                    tickfont=dict(size=9.5, color=MUTED),
                ),
                line=dict(color=CANVAS, width=0.5),
            ),
            showlegend=False,
            hovertemplate="Sunlight %{x:.3f} kW/m² · Error %{y:,.0f} kW<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=hour,
            y=resid,
            mode="markers",
            name="Forecast Error",
            showlegend=False,
            marker=dict(size=6, color=SKY, opacity=0.85, line=dict(color=CANVAS, width=0.5)),
            hovertemplate="%{x:.1f}h · Error %{y:,.0f} kW<extra></extra>",
        ),
        row=1,
        col=2,
    )
    for x0, x1 in ((0, 5.75), (18.75, 24)):
        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor="rgba(93, 173, 226, 0.08)",
            line_width=0,
            row=1,
            col=2,
        )

    day = p2_scored["IRRADIATION"].to_numpy(dtype=float) > 0
    active = p2_scored["ACTIVE_INVERTERS"].to_numpy()
    abs_err = np.abs(
        p2_scored["AC_POWER"].to_numpy(dtype=float)
        - p2_scored["PREDICTED_AC_POWER_KW"].to_numpy(dtype=float)
    )
    regimes = [
        ("All 22<br>Healthy", day & (active == 22), SKY),
        ("Partial<br>(1–21)", day & (active > 0) & (active < 22), AMBER),
        ("Outage<br>(0/22)", day & (active == 0), GOLD),
    ]
    labels, maes, counts, colors = [], [], [], []
    for label, mask, color in regimes:
        n = int(mask.sum())
        labels.append(label)
        maes.append(float(abs_err[mask].mean()) if n else 0.0)
        counts.append(n)
        colors.append(color)
    fig.add_trace(
        go.Bar(
            x=labels,
            y=maes,
            marker=dict(color=colors, line=dict(color=AXIS, width=1)),
            width=0.52,
            showlegend=False,
            text=[f"{m:,.0f} kW" for m in maes],
            textposition="outside",
            textfont=dict(color=TEXT, size=11),
            customdata=counts,
            hovertemplate="%{x}: Avg Error %{y:,.0f} kW (%{customdata} readings)<extra></extra>",
        ),
        row=1,
        col=3,
    )

    apply_plotly_telemetry_layout(
        fig,
        title="Error Analysis — Sudden Cloud Swings (Plant 1) & Inverter Dropouts (Plant 2)",
        height=465,
        top=98,
        hovermode="closest",
    )
    fig.update_layout(margin=dict(l=58, r=20, t=98, b=96))
    fig.update_xaxes(title_text="Sunlight (kW/m²)", row=1, col=1)
    fig.update_yaxes(title_text="Actual − Predicted (kW)", row=1, col=1)
    fig.update_xaxes(title_text="Hour of Day", range=[0, 24], dtick=4, row=1, col=2)
    fig.update_yaxes(title_text="Actual − Predicted (kW)", row=1, col=2)
    fig.update_xaxes(tickangle=0, row=1, col=3)
    fig.update_yaxes(title_text="Avg Error (kW)", range=[0, max(maes) * 1.24], row=1, col=3)
    fig.update_annotations(font=dict(size=12, color=TEXT, family=FONT), yshift=10)
    return fig
