"""Reusable Streamlit UI components for the VisionTrack AI dashboard."""

from __future__ import annotations

from typing import Any

import streamlit as st


def render_header(title: str, subtitle: str | None = None) -> None:
    """Render a page header."""
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def render_empty_state(message: str) -> None:
    """Render a friendly empty state."""
    st.info(message)


def render_error(message: str) -> None:
    """Render an error message."""
    st.error(message)


def render_success(message: str) -> None:
    """Render a success message."""
    st.success(message)


def render_metric_row(metrics: dict[str, Any]) -> None:
    """Render a row of Streamlit metrics."""
    if not metrics:
        render_empty_state("No metrics are available yet.")
        return
    columns = st.columns(len(metrics))
    for column, (label, value) in zip(columns, metrics.items(), strict=False):
        with column:
            st.metric(label, value)


def render_detection_table(detections: Any) -> None:
    """Render detection details in a table."""
    if not detections:
        render_empty_state("No detections were found.")
        return
    rows = []
    for detection in detections:
        rows.append(
            {
                "label": getattr(detection, "label", "unknown"),
                "confidence": round(float(getattr(detection, "confidence", 0.0)), 3),
                "x1": getattr(detection, "x1", None),
                "y1": getattr(detection, "y1", None),
                "x2": getattr(detection, "x2", None),
                "y2": getattr(detection, "y2", None),
            }
        )
    st.dataframe(rows, use_container_width=True)
