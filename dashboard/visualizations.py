"""Plotly chart builders for the VisionTrack AI dashboard."""

from __future__ import annotations

from typing import Any

import plotly.express as px
import plotly.graph_objects as go


def build_count_chart(counts: dict[str, int]) -> Any:
    """Build a bar chart of object counts per class."""
    if not counts:
        return None
    labels = list(counts.keys())
    values = [int(counts[label]) for label in labels]
    figure = px.bar(
        x=labels, y=values, labels={"x": "Class", "y": "Count"}, title="Object counts by class"
    )
    figure.update_layout(showlegend=False)
    return figure


def build_directional_chart(directional_counts: dict[str, Any]) -> Any:
    """Build a grouped bar chart for IN and OUT counts."""
    if not directional_counts:
        return None
    labels = list(directional_counts.keys())
    in_values = [int((directional_counts[label] or {}).get("in", 0)) for label in labels]
    out_values = [int((directional_counts[label] or {}).get("out", 0)) for label in labels]
    figure = go.Figure()
    figure.add_bar(name="IN", x=labels, y=in_values)
    figure.add_bar(name="OUT", x=labels, y=out_values)
    figure.update_layout(barmode="group", title="Directional counts")
    return figure


def build_processing_chart(metrics: dict[str, Any]) -> Any:
    """Build a simple bar chart for processing statistics."""
    if not metrics:
        return None
    labels = list(metrics.keys())
    values = [float(metrics[label]) for label in labels]
    figure = px.bar(
        x=labels, y=values, labels={"x": "Metric", "y": "Value"}, title="Processing statistics"
    )
    figure.update_layout(showlegend=False)
    return figure
