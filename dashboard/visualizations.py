"""Plotly chart builders for the VisionTrack AI dashboard."""

from __future__ import annotations

from typing import Any

import plotly.express as px
import plotly.graph_objects as go


def build_count_chart(counts: dict[str, int], title: str = "Object counts by class") -> Any:
    """Build a bar chart of object counts per class."""
    if not counts:
        return None
    labels = [str(key) for key in counts]
    values = [int(counts[key]) for key in counts]
    figure = px.bar(x=labels, y=values, labels={"x": "Class", "y": "Count"}, title=title)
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


def build_crossing_timeline(events: list[dict[str, Any]]) -> Any:
    """Build a timeline of line-crossing events grouped by direction."""
    if not events:
        return None
    rows = []
    for event in events:
        timestamp = event.get("timestamp_seconds")
        if timestamp is None:
            timestamp = float(event.get("source_frame", event.get("frame", 0)) or 0)
        rows.append(
            {
                "time_seconds": float(timestamp),
                "direction": str(event.get("direction", "unknown")).upper(),
                "class": str(event.get("label", "unknown")),
                "track_id": event.get("track_id"),
            }
        )
    if not rows:
        return None
    figure = px.scatter(
        rows,
        x="time_seconds",
        y="class",
        color="direction",
        hover_data=["track_id"],
        title="Line-crossing events over time",
        labels={"time_seconds": "Time (seconds)", "class": "Class"},
    )
    figure.update_traces(marker={"size": 11, "symbol": "diamond"})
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
