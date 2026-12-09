"""Interactive Bokeh dashboard, saved as one self-contained HTML file (no server needed)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from bokeh.io import save
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, Div, HoverTool, Span, TabPanel, Tabs
from bokeh.plotting import figure
from bokeh.resources import INLINE


def _ms(ts) -> float:
    return pd.Timestamp(ts).timestamp() * 1000.0


def build_dashboard(df: pd.DataFrame, alarms: pd.DataFrame, rul_pred: pd.DataFrame | None,
                    path: Path, title: str = "Bearing health monitoring") -> Path:
    alarms = alarms.set_index("bearing_id")
    panels = []
    for bid, g in df.groupby("bearing_id", sort=True):
        a = alarms.loc[bid]
        src = ColumnDataSource({
            "timestamp": g["timestamp"], "hi": g["hi"].clip(lower=1e-3),
            "rms": g["rms"], "kurtosis": g["kurtosis"],
        })
        hover = [("time", "@timestamp{%F %H:%M}"), ("health index", "@hi{0.00}"),
                 ("RMS (g)", "@rms{0.000}"), ("kurtosis", "@kurtosis{0.00}")]

        p_hi = figure(title=f"{bid}: health index (alarm limit = 1)", x_axis_type="datetime",
                      y_axis_type="log", height=260, width=950, tools="pan,wheel_zoom,box_zoom,reset,save")
        p_hi.line("timestamp", "hi", source=src, line_width=1.2, color="firebrick" if a["failed"] else "gray")
        p_hi.add_layout(Span(location=1.0, dimension="width", line_dash="dashed", line_color="black"))
        if pd.notna(a["alarm_time"]):
            p_hi.add_layout(Span(location=_ms(a["alarm_time"]), dimension="height",
                                 line_color="orange", line_width=2))
        p_hi.add_tools(HoverTool(tooltips=hover, formatters={"@timestamp": "datetime"}))

        p_feat = figure(title="RMS and kurtosis", x_axis_type="datetime", y_axis_type="log",
                        height=220, width=950, x_range=p_hi.x_range, tools="pan,wheel_zoom,box_zoom,reset")
        p_feat.line("timestamp", "rms", source=src, legend_label="RMS (g)", color="navy")
        p_feat.line("timestamp", "kurtosis", source=src, legend_label="kurtosis", color="seagreen")
        p_feat.legend.location = "top_left"

        status = (f"<b>Documented failure:</b> {a['documented_mode']}" if a["failed"]
                  else "<b>No documented failure</b>")
        if pd.notna(a["alarm_time"]):
            status += (f" &nbsp;|&nbsp; <b>Alarm:</b> {pd.Timestamp(a['alarm_time']):%Y-%m-%d %H:%M}"
                       f" ({a['lead_time_hours']:.1f} h before end of test)")
        else:
            status += " &nbsp;|&nbsp; no alarm raised"
        children = [Div(text=status), p_hi, p_feat]

        if rul_pred is not None and bid in set(rul_pred["bearing_id"]):
            r = rul_pred[rul_pred["bearing_id"] == bid]
            rsrc = ColumnDataSource(r)
            p_rul = figure(title="Remaining useful life after alarm (leave-one-bearing-out)",
                           height=240, width=950, x_axis_label="hours since alarm", y_axis_label="RUL (hours)")
            p_rul.line("hours_since_alarm", "rul_hours", source=rsrc, line_width=3, color="black", legend_label="true")
            for m, colour in (("baseline", "gray"), ("exponential", "darkorange"), ("random_forest", "royalblue")):
                p_rul.line("hours_since_alarm", f"pred_{m}", source=rsrc, color=colour, legend_label=m)
            p_rul.legend.location = "top_right"
            children.append(p_rul)

        panels.append(TabPanel(child=column(*children), title=bid))

    layout = column(Div(text=f"<h2>{title}</h2>"), Tabs(tabs=panels))
    save(layout, filename=str(path), resources=INLINE, title=title)
    return path
