"""
Stage 3b (Phase 4): bubble + drill-down + adoption curves + velocity panel.

Top-left panel: enhanced keyword-centric animated bubble chart.
  - Trails: each bubble leaves a fading vertical streak showing its
    adoption trajectory over the last N weeks (configurable).
  - Decay: bubbles whose rolling velocity is low desaturate, so dying
    topics fade visibly while live ones stay vivid.
  - Follower-weighted reach: Y-axis can be raw account count
    (n_accounts_active) OR the sum of adopter follower counts
    (weighted_reach). Selected with --y-metric.
  - Platform encoding: bubble *symbol* distinguishes TikTok / Instagram
    / unknown, so cross-platform vs. single-platform spread is readable.
  - X-axis jitter (Phase 3): a deterministic per-keyword offset of up
    to ±2 days spreads bubbles whose origin_week ties, so the labels
    stay readable when many keywords start in the same week. The hover
    tooltip still shows the canonical origin_week_label.
  - The cumulative-threshold slider hides any keyword (and its trail)
    that hasn't reached the threshold yet.

Top-right panel: drill-down (Phase 3).
  - Side panel listing the top-N posts mentioning the selected keyword
    during the currently-visible animation frame's week. Sorted by
    follower_count descending so the highest-reach posts come first.
  - Posts are pre-indexed server-side by (keyword, frame_week_label),
    embedded in the HTML; the JS layer is a dict lookup and render. The
    keyword is highlighted (<mark>) inline within each post's text.
  - Panel updates on every selection change (hover or click) AND every
    frame change, so scrubbing the slider scrolls through "what they
    were saying in week X" for the pinned keyword.

Middle panel: per-keyword adoption curves (Phase 2).
  - One line per keyword, plotted against the same Y metric as the
    bubble chart, so the two panels are two views of the same number.
  - Curves are uniquely colored within the panel (the bubble panel
    stays colored by originator). End-of-line labels carry the keyword.
  - Playhead: a vertical line on the curves tracks the bubble panel's
    animation frame.

Bottom panel: weekly-velocity stacked-area chart (Phase 4).
  - Y axis = Δ posts per week for each keyword, stacked into one
    "stream". Same per-keyword colors as the curves above so the visual
    grammar carries across panels. Total stream height at time T equals
    total weekly posting activity for the tracked keywords; individual
    band thickness is the per-keyword contribution.
  - Answers "when did the ecosystem peak?" and "is this week's surge
    being driven by one keyword or three?" without forcing the user to
    read derivatives off the curves above.
  - Linked to the same selection state and the same playhead.

Linked selection (Phase 2, extended Phase 4): hovering or clicking a
bubble, a curve, or a velocity band all set the same effective-selection
state. The bubble panel's main trace dims non-matching points (per-point
opacity, applied to every frame so the highlight persists during
scrubbing). The curves panel dims non-matching lines (per-trace opacity
+ line width). The velocity panel dims non-matching bands. The
drill-down panel filters to the selected keyword in the current frame's
week. Click toggles a pinned selection; click again to unpin.

Optional fields in the posts JSONL (gracefully degraded if missing):
  - follower_count       : per post; defaults to 1 (equal weighting).
  - platform             : per post; defaults to "unknown".
  - account_followers_at : per post; defaults to posted_at.

Reads:
    - <repo>/data/synthetic_posts.jsonl
    - <repo>/outputs/keyword_spread.json
    - <repo>/outputs/accounts.json   (optional; see data_contract.md §5.1)

Writes:
    - <repo>/outputs/spread_bubbles.html    (self-contained, offline-OK)
"""
from __future__ import annotations
import argparse
import hashlib
import json
import logging
import re
from pathlib import Path

import pandas as pd
import plotly.colors as pc
import plotly.graph_objects as go
import plotly.io as pio
from plotly.offline import get_plotlyjs

from _io_utils import (
    clean,
    load_posts as _load_posts_shared,
    build_follower_history,
    follower_count_at,
    load_accounts,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


# Symbol per platform. Filled symbols read well at small sizes with text on top.
PLATFORM_SYMBOLS = {
    "tiktok": "diamond",
    "instagram": "circle",
    "unknown": "square",
}


def _keyword_pattern(kw: str) -> re.Pattern[str]:
    if " " in kw or "-" in kw:
        return re.compile(re.escape(kw), re.IGNORECASE)
    return re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE)


def _hex_to_rgba(hex_or_rgb: str, alpha: float) -> str:
    """Accept '#rrggbb' or 'rgb(r,g,b)' and return 'rgba(r,g,b,a)'."""
    if hex_or_rgb.startswith("#"):
        h = hex_or_rgb.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    elif hex_or_rgb.startswith("rgb"):
        nums = hex_or_rgb[hex_or_rgb.index("(") + 1 : hex_or_rgb.index(")")]
        r, g, b = [int(float(x)) for x in nums.split(",")[:3]]
    else:
        # Fallback to a neutral grey
        r, g, b = 120, 120, 120
    return f"rgba({r},{g},{b},{alpha:.3f})"


# How many days of horizontal jitter to spread bubbles whose origin_week ties.
# Origin weeks are anchored to week boundaries, so multiple keywords born in
# the same week land on identical X. A small deterministic per-keyword offset
# breaks visual ties without distorting the "born in week of <date>" semantic
# (the hover tooltip still shows the canonical origin_week_label).
_JITTER_SPREAD_DAYS = 4.5


def _kw_jitter_days(kw: str) -> float:
    """Deterministic per-keyword X-jitter in days, range ≈ [-2.25, +2.25].

    Hash-based so the same keyword always lands in the same spot across
    runs (no flicker between rebuilds), and so the spread is uniform-ish
    across the keyword set without needing to coordinate placements.
    """
    h = int(hashlib.md5(kw.encode("utf-8")).hexdigest(), 16) % 10_000
    return (h / 10_000.0 - 0.5) * _JITTER_SPREAD_DAYS


def load_posts(path: Path) -> pd.DataFrame:
    """Visualizer-local loader: shared load_posts + tz-naive normalization.

    The plotly date_range / Period arithmetic downstream is simpler with
    tz-naive timestamps, so we strip the tz info here. Everything else is
    inherited from _io_utils.
    """
    df = _load_posts_shared(path)
    df["posted_at_dt"] = df["posted_at_dt"].dt.tz_localize(None)
    df["account_followers_at_dt"] = df["account_followers_at_dt"].dt.tz_localize(None)
    return df


def build_bubble_frames(
    df: pd.DataFrame,
    keywords: list[str],
    *,
    accounts: dict[str, dict] | None = None,
    velocity_window: int = 3,
) -> pd.DataFrame:
    """One row per (keyword, frame_week) with enriched metrics.

    When ``accounts`` (an in-memory ``accounts.json``) is provided, the
    per-account ``follower_history`` is used for point-in-time
    ``weighted_reach`` lookups — so an account's contribution to the
    weighted reach in week W reflects its follower count at week W, not
    its eventual maximum. Falls back to a JSONL-derived ``.max()``
    estimate when ``accounts`` is ``None`` (no sidecar present).

    Platform per account is taken from ``accounts`` if present; otherwise
    it's the mode of the platform values seen in the dataframe.
    """
    df = df.copy()
    df["week"] = df["posted_at_dt"].dt.to_period("W").dt.start_time
    weeks = pd.date_range(df["week"].min(), df["week"].max(), freq="7D")
    all_accounts = sorted(df["account_id"].unique())

    # Per-account lookup tables. The accounts.json sidecar is the preferred
    # source; without it, we derive equivalent shapes from the dataframe.
    history_by_acct: dict[str, list[dict]] = {}
    platform_by_acct: dict[str, str] = {}
    latest_followers_by_acct: dict[str, int] = {}

    if accounts:
        for acct, meta in accounts.items():
            history_by_acct[acct] = meta.get("follower_history", [])
            platform_by_acct[acct] = str(meta.get("platform", "unknown"))
            latest_followers_by_acct[acct] = int(meta.get("follower_count", 1))
    else:
        # Derive from the JSONL (matches accounts.json content deterministically).
        # We strip tz here to match the visualizer's tz-naive convention; the
        # history's `at` timestamps are stored as ISO strings either way.
        derived_history = build_follower_history(df)
        history_by_acct.update(derived_history)
        for acct, sub in df.groupby("account_id"):
            mode = sub["platform"].mode()
            platform_by_acct[acct] = str(mode.iat[0]) if not mode.empty else "unknown"
            h = derived_history.get(acct, [])
            latest_followers_by_acct[acct] = int(h[-1]["count"]) if h else int(sub["follower_count"].max())

    def reach_at(acct: str, when) -> int:
        """Point-in-time follower count for `acct` at `when`."""
        return follower_count_at(
            history_by_acct.get(acct, []),
            when,
            default=latest_followers_by_acct.get(acct, 1),
        )

    rows: list[dict] = []
    for kw in keywords:
        pat = _keyword_pattern(kw)
        mask = df["text_clean"].str.contains(pat, regex=True, na=False)
        hits = df.loc[mask, ["account_id", "week"]]
        if hits.empty:
            continue

        cube = (
            hits.groupby(["week", "account_id"]).size().unstack(fill_value=0)
            .reindex(index=weeks, columns=all_accounts, fill_value=0)
            .cumsum()
        )

        first_use_by_acct = hits.groupby("account_id")["week"].min()
        originator = str(first_use_by_acct.idxmin())
        origin_week = first_use_by_acct.min()
        origin_week_label = origin_week.strftime("%d %b %Y")
        # Jittered X for plotting: keeps origin_week as the canonical truth
        # (used in hover labels), spreads visually-tied bubbles horizontally.
        origin_week_plot = origin_week + pd.Timedelta(days=_kw_jitter_days(kw))
        originator_platform = platform_by_acct.get(originator, "unknown")

        prev_total = 0
        recent_deltas: list[int] = []
        for week in weeks:
            counts = cube.loc[week]
            total = int(counts.sum())
            n_active = int((counts > 0).sum())

            active_idx = counts[counts > 0].index
            # Sum point-in-time follower counts: each adopter contributes
            # the followers they had this week, not their eventual peak.
            weighted_reach = sum(
                reach_at(str(a), week) for a in active_idx
            )

            weekly_delta = total - prev_total
            recent_deltas.append(weekly_delta)
            if len(recent_deltas) > velocity_window:
                recent_deltas.pop(0)
            rolling_velocity = (
                sum(recent_deltas) / len(recent_deltas) if recent_deltas else 0.0
            )

            rows.append(
                {
                    "keyword": kw,
                    "originator": originator,
                    "originator_platform": originator_platform,
                    "origin_week": origin_week,
                    "origin_week_plot": origin_week_plot,
                    "origin_week_label": origin_week_label,
                    "frame_week": week,
                    "frame_label": week.strftime("%d %b %Y"),
                    "cumulative": total,
                    "weekly_delta": weekly_delta,
                    "rolling_velocity": rolling_velocity,
                    "n_accounts_active": n_active,
                    "weighted_reach": int(weighted_reach),
                }
            )
            prev_total = total

    return pd.DataFrame(rows)


def build_figure(
    bubble_df: pd.DataFrame,
    *,
    y_metric: str,
    trail_length: int,
    frame_duration: int,
    size_max: int = 55,
    decay_floor: float = 0.30,
) -> go.Figure:
    """Build a go.Figure with main + trail traces, animated by frame_week."""
    weeks = sorted(bubble_df["frame_week"].unique())
    originators = sorted(bubble_df["originator"].unique())
    platforms = sorted(bubble_df["originator_platform"].unique())

    palette = pc.qualitative.Plotly  # 10 distinct hues, recycled if more
    color_map = {o: palette[i % len(palette)] for i, o in enumerate(originators)}

    # sizeref normalises bubble area so that the largest cumulative ≈ size_max.
    max_cum = max(int(bubble_df["cumulative"].max()), 1)
    sizeref = 2.0 * max_cum / (size_max ** 2)

    peak_velocity = max(float(bubble_df["rolling_velocity"].max()), 1e-9)

    def opacity_from_velocity(v: float) -> float:
        # decay_floor at v=0, 1.0 at v>=peak. Linear in between.
        return decay_floor + (1.0 - decay_floor) * min(max(v, 0.0), peak_velocity) / peak_velocity

    y_axis_label = {
        "weighted_reach": "Reach pondéré (somme des followers)",
        "n_accounts_active": "Nombre de comptes ayant adopté",
    }.get(y_metric, y_metric)

    y_max = float(bubble_df[y_metric].max())
    y_range = [-(0.05 * y_max + 0.5), y_max * 1.10 + 0.5]

    def main_trace_for_frame(week) -> go.Scatter:
        cur = bubble_df[bubble_df["frame_week"] == week]
        marker_colors = [
            _hex_to_rgba(color_map[r.originator], opacity_from_velocity(r.rolling_velocity))
            for r in cur.itertuples()
        ]
        symbols = [PLATFORM_SYMBOLS.get(p, "square") for p in cur["originator_platform"]]

        # customdata layout (index used by JS slider must stay at 0 = cumulative):
        # 0 cumulative, 1 originator, 2 origin_week_label, 3 n_accounts_active,
        # 4 frame_label, 5 weekly_delta, 6 rolling_velocity, 7 weighted_reach,
        # 8 originator_platform
        customdata = cur[
            [
                "cumulative",
                "originator",
                "origin_week_label",
                "n_accounts_active",
                "frame_label",
                "weekly_delta",
                "rolling_velocity",
                "weighted_reach",
                "originator_platform",
            ]
        ].values

        return go.Scatter(
            x=cur["origin_week_plot"],
            y=cur[y_metric],
            mode="markers+text",
            text=cur["keyword"].tolist(),
            textposition="middle center",
            textfont=dict(size=11, color="white", family="Helvetica, Arial, sans-serif"),
            marker=dict(
                # .tolist() keeps Plotly's JSON serializer in JSON-array mode
                # (not its 'bdata' binary mode), which the threshold-filter JS
                # needs to be able to iterate marker.size in place.
                size=cur["cumulative"].tolist(),
                sizemode="area",
                sizeref=sizeref,
                sizemin=4,
                color=marker_colors,
                symbol=symbols,
                line=dict(width=1, color="rgba(255,255,255,0.65)"),
            ),
            customdata=customdata,
            hovertemplate=(
                "<b>%{text}</b><br>"
                "Compte d'origine : %{customdata[1]} (%{customdata[8]})<br>"
                "Première apparition : %{customdata[2]}<br>"
                "Comptes ayant adopté : %{customdata[3]}<br>"
                "Reach pondéré : %{customdata[7]:,}<br>"
                "Posts cumulés : %{customdata[0]}<br>"
                "Δ semaine : %{customdata[5]}<br>"
                "Vélocité (moy. mobile) : %{customdata[6]:.1f}<br>"
                "Date : %{customdata[4]}"
                "<extra></extra>"
            ),
            name="Mots-clés",
            showlegend=False,
        )

    def trail_trace_for_frame(frame_idx: int) -> go.Scatter:
        """Stack the past `trail_length` frames with decreasing opacity and size."""
        cur_week = weeks[frame_idx]
        cur = bubble_df[bubble_df["frame_week"] == cur_week].set_index("keyword")

        xs, ys, colors, sizes, customs = [], [], [], [], []
        for lag in range(1, trail_length + 1):
            past_idx = frame_idx - lag
            if past_idx < 0:
                break
            past_week = weeks[past_idx]
            past = bubble_df[bubble_df["frame_week"] == past_week]

            # Fade and shrink with lag. Tunable curve.
            fade = max(0.04, 0.35 * (1.0 - lag / (trail_length + 1)))
            shrink = max(0.25, 1.0 - lag * 0.18)

            for r in past.itertuples():
                # Use the keyword's CURRENT cumulative for slider filtering,
                # so trails disappear in sync with their main bubble.
                kw_current_cum = (
                    int(cur.loc[r.keyword, "cumulative"]) if r.keyword in cur.index else 0
                )
                xs.append(r.origin_week_plot)
                ys.append(getattr(r, y_metric))
                colors.append(_hex_to_rgba(color_map[r.originator], fade))
                # Size encodes the historical cumulative, scaled by shrink factor.
                sizes.append(max(r.cumulative * shrink, 0))
                customs.append([kw_current_cum])

        return go.Scatter(
            x=xs,
            y=ys,
            mode="markers",
            marker=dict(
                size=sizes,
                sizemode="area",
                sizeref=sizeref,
                sizemin=1,
                color=colors,
                line=dict(width=0),
            ),
            customdata=customs,
            hoverinfo="skip",
            name="Trajectoire",
            showlegend=False,
        )

    # ---- Build frames -----------------------------------------------------
    frames = []
    for i, week in enumerate(weeks):
        frames.append(
            go.Frame(
                data=[trail_trace_for_frame(i), main_trace_for_frame(week)],
                name=week.strftime("%d %b %Y"),
            )
        )

    # ---- Legend-only dummy traces ----------------------------------------
    legend_traces: list[go.Scatter] = []
    for orig in originators:
        legend_traces.append(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(size=12, color=color_map[orig], symbol="circle"),
                name=orig,
                legendgroup="originator",
                legendgrouptitle_text="Compte d'origine",
                showlegend=True,
                hoverinfo="skip",
            )
        )
    for plat in platforms:
        legend_traces.append(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(
                    size=12,
                    color="rgba(110,110,110,0.85)",
                    symbol=PLATFORM_SYMBOLS.get(plat, "square"),
                ),
                name=plat,
                legendgroup="platform",
                legendgrouptitle_text="Plateforme",
                showlegend=True,
                hoverinfo="skip",
            )
        )

    # Initial visible data is frame 0's traces plus the (empty) legend traces.
    initial_trail = trail_trace_for_frame(0)
    initial_main = main_trace_for_frame(weeks[0])
    initial_data = [initial_trail, initial_main, *legend_traces]

    # ---- Slider & play button --------------------------------------------
    half = max(frame_duration // 2, 1)
    slider_steps = [
        dict(
            method="animate",
            label=week.strftime("%d %b %Y"),
            args=[
                [week.strftime("%d %b %Y")],
                dict(
                    mode="immediate",
                    frame=dict(duration=frame_duration, redraw=True),
                    transition=dict(duration=half),
                ),
            ],
        )
        for week in weeks
    ]

    play_button = dict(
        type="buttons",
        showactive=False,
        x=0.0,
        xanchor="left",
        y=-0.12,
        yanchor="top",
        buttons=[
            dict(
                label="▶ Lecture",
                method="animate",
                args=[
                    None,
                    dict(
                        frame=dict(duration=frame_duration, redraw=True),
                        transition=dict(duration=half),
                        fromcurrent=True,
                        mode="immediate",
                    ),
                ],
            ),
            dict(
                label="⏸ Pause",
                method="animate",
                args=[
                    [None],
                    dict(
                        frame=dict(duration=0, redraw=False),
                        transition=dict(duration=0),
                        mode="immediate",
                    ),
                ],
            ),
        ],
    )

    fig = go.Figure(data=initial_data, frames=frames)
    fig.update_layout(
        height=620,
        margin=dict(l=70, r=20, t=20, b=90),
        xaxis_title="Première apparition",
        yaxis_title=y_axis_label,
        yaxis=dict(range=y_range),
        sliders=[
            dict(
                active=0,
                currentvalue=dict(prefix="Semaine : ", font=dict(size=13)),
                pad=dict(t=40, b=10),
                steps=slider_steps,
                x=0.08,
                len=0.9,
            )
        ],
        updatemenus=[play_button],
        legend=dict(
            orientation="v",
            x=1.02,
            xanchor="left",
            y=1.0,
            yanchor="top",
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="#e2e2e2",
            borderwidth=1,
            groupclick="toggleitem",
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# Phase 2: linked adoption-curves panel

def build_curves_figure(
    bubble_df: pd.DataFrame,
    *,
    y_metric: str,
    y_axis_label: str,
) -> go.Figure:
    """Build the per-keyword adoption-curves panel.

    One Scatter trace per keyword, plotted against the same Y metric as
    the bubble chart. Curves are uniquely colored within this panel so
    individual lines are distinguishable (the bubble chart's
    originator-keyed colors aren't unique per keyword). Each curve has
    its keyword written at its right end so users can read the labels
    without a legend.

    A vertical playhead line is added at the earliest frame; the HTML
    layer moves it when the bubble chart's slider scrubs.

    Trace `name` equals the keyword exactly — that's the join key the
    cross-panel JS uses for hover/click linking.
    """
    keywords = list(dict.fromkeys(bubble_df["keyword"].tolist()))
    palette = pc.qualitative.Plotly
    color_by_kw = {kw: palette[i % len(palette)] for i, kw in enumerate(keywords)}

    weeks = sorted(bubble_df["frame_week"].unique())
    first_week, last_week = weeks[0], weeks[-1]

    fig = go.Figure()

    # The reference shape that the JS playhead will animate. Placed via
    # layout.shapes so updates are cheap (single relayout).
    fig.add_shape(
        type="line",
        x0=first_week, x1=first_week,
        yref="paper", y0=0, y1=1,
        line=dict(color="rgba(60,60,60,0.55)", width=1.5, dash="dash"),
        layer="above",
    )

    # One line per keyword, plus a single end-cap marker carrying the label.
    for kw in keywords:
        sub = (
            bubble_df[bubble_df["keyword"] == kw]
            .sort_values("frame_week")
            .reset_index(drop=True)
        )
        last_row = sub.iloc[-1]
        color = color_by_kw[kw]
        # The curve itself.
        fig.add_trace(
            go.Scatter(
                x=sub["frame_week"],
                y=sub[y_metric],
                mode="lines",
                name=kw,                   # join key for cross-panel JS
                line=dict(color=color, width=2.2),
                opacity=0.85,
                customdata=sub[["cumulative", "n_accounts_active", "weighted_reach"]].values,
                hovertemplate=(
                    f"<b>{kw}</b><br>"
                    "Semaine : %{x|%d %b %Y}<br>"
                    f"{y_axis_label} : %{{y:,}}<br>"
                    "Posts cumulés : %{customdata[0]}<br>"
                    "Comptes : %{customdata[1]}<br>"
                    "<extra></extra>"
                ),
                legendgroup=kw,
                showlegend=False,
            )
        )
        # End-cap label trace. Lives at the rightmost (last_week) point
        # of each curve. Same `name` so the cross-panel JS dims it as a
        # unit with the line.
        fig.add_trace(
            go.Scatter(
                x=[last_row["frame_week"]],
                y=[last_row[y_metric]],
                mode="markers+text",
                name=kw,
                marker=dict(size=6, color=color),
                text=[f"  {kw}"],
                textposition="middle right",
                textfont=dict(size=10, color="#444"),
                hoverinfo="skip",
                legendgroup=kw,
                showlegend=False,
            )
        )

    # X axis bounds: extend slightly right so end-cap labels don't get clipped.
    span = (last_week - first_week).days or 7
    x_pad_right = pd.Timedelta(days=max(int(span * 0.18), 7))

    fig.update_layout(
        margin=dict(l=60, r=20, t=10, b=40),
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis=dict(
            range=[first_week, last_week + x_pad_right],
            title=None,
            showgrid=True, gridcolor="#f0f0f0", zeroline=False,
            tickformat="%d %b",
        ),
        yaxis=dict(
            title=y_axis_label,
            showgrid=True, gridcolor="#f0f0f0", zeroline=False,
            rangemode="tozero",
        ),
        hovermode="closest",
        showlegend=False,
    )
    return fig


# ---------------------------------------------------------------------------
# Phase 4: velocity panel — stacked weekly_delta over time

def build_velocity_figure(bubble_df: pd.DataFrame) -> go.Figure:
    """Stacked-area chart of weekly_delta per keyword.

    The curves panel shows cumulative (how big has it gotten). This panel
    shows the derivative — how many posts THIS WEEK — stacked so that
    total stream height at time T equals total weekly posting activity
    for the tracked keywords. Each band's thickness at T is how much one
    keyword contributed to the surge in week T.

    Same per-keyword color palette as ``build_curves_figure`` — the join
    key for the cross-panel JS is, again, the trace ``name`` (the
    keyword). One ``stackgroup`` so Plotly handles the actual stacking
    arithmetic for us.

    A vertical playhead line at the earliest frame mirrors the one on
    the curves panel; the HTML layer keeps both shapes in sync with the
    bubble slider.
    """
    keywords = list(dict.fromkeys(bubble_df["keyword"].tolist()))
    palette = pc.qualitative.Plotly
    color_by_kw = {kw: palette[i % len(palette)] for i, kw in enumerate(keywords)}

    weeks = sorted(bubble_df["frame_week"].unique())
    first_week, last_week = weeks[0], weeks[-1]

    fig = go.Figure()
    fig.add_shape(
        type="line",
        x0=first_week, x1=first_week,
        yref="paper", y0=0, y1=1,
        line=dict(color="rgba(60,60,60,0.55)", width=1.5, dash="dash"),
        layer="above",
    )

    for kw in keywords:
        sub = (
            bubble_df[bubble_df["keyword"] == kw]
            .sort_values("frame_week")
            .reset_index(drop=True)
        )
        # Floor at 0: weekly_delta is conceptually non-negative (cumulative
        # is monotone), but guard against any sentinel values.
        deltas = sub["weekly_delta"].clip(lower=0).astype(int).tolist()
        color = color_by_kw[kw]
        # fillcolor with light alpha — the line itself stays at full
        # opacity so the per-band boundary reads cleanly when bands are
        # thin. Plotly's stackgroup handles cumulative summation; the JS
        # cross-link layer just modulates per-trace opacity, which
        # affects both line and fill, so dimming feels uniform.
        fig.add_trace(
            go.Scatter(
                x=sub["frame_week"].tolist(),
                y=deltas,
                mode="lines",
                name=kw,                           # join key for cross-panel JS
                stackgroup="velocity",
                line=dict(color=color, width=1.1),
                # Default alpha 0.55 — readable when several bands are
                # stacked. The JS layer restyles fillcolor (not opacity)
                # on highlight because Plotly's trace.opacity isn't
                # honored for stacked-Scatter fills; it caches each
                # trace's line.color as the canonical base hue.
                fillcolor=_hex_to_rgba(color, 0.55),
                customdata=sub[["cumulative", "rolling_velocity"]].values,
                hovertemplate=(
                    f"<b>{kw}</b><br>"
                    "Semaine : %{x|%d %b %Y}<br>"
                    "Δ posts : %{y}<br>"
                    "Posts cumulés : %{customdata[0]}<br>"
                    "Vélocité (moy. mobile) : %{customdata[1]:.1f}<br>"
                    "<extra></extra>"
                ),
                showlegend=False,
            )
        )

    fig.update_layout(
        margin=dict(l=60, r=20, t=10, b=40),
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis=dict(
            range=[first_week, last_week],
            title=None,
            showgrid=True, gridcolor="#f0f0f0", zeroline=False,
            tickformat="%d %b",
        ),
        yaxis=dict(
            title="Δ posts / semaine (empilé)",
            showgrid=True, gridcolor="#f0f0f0", zeroline=False,
            rangemode="tozero",
        ),
        hovermode="x unified",   # one tooltip per X, all bands at that week
        showlegend=False,
    )
    return fig


# ---------------------------------------------------------------------------
# Phase 3: drill-down — top posts per (keyword, frame_week)

def prepare_posts_drilldown(
    df: pd.DataFrame,
    keywords: list[str],
    *,
    max_per_cell: int = 50,
) -> dict[str, dict[str, list[dict]]]:
    """For each (keyword, frame_week) pair, list the matching posts sorted
    by follower_count desc (then posted_at desc). The HTML side panel
    consumes this server-side index — JS just does a dict lookup, no
    regex matching at render time.

    Frame-week bucketing uses the same ``to_period("W").dt.start_time``
    convention as ``build_bubble_frames``, and the same label format
    ``"%d %b %Y"`` as the slider, so dict keys line up with the active
    slider step name exactly.

    Returns a 2-level dict ``{keyword: {frame_week_label: [post, ...]}}``
    where each ``post`` carries the minimal fields the panel needs to
    render a card: post_id, account_id, platform, posted_at (ISO),
    follower_count, text. ``max_per_cell`` caps how many posts per cell
    are embedded; the panel itself shows a smaller top-N from this list
    (defaulting to 5 via ``--top-posts``).
    """
    if not keywords:
        return {}

    work = df.copy()
    work["week"] = work["posted_at_dt"].dt.to_period("W").dt.start_time
    work["frame_label"] = work["week"].dt.strftime("%d %b %Y")
    # Sort once globally — groups inherit the order.
    work = work.sort_values(
        ["follower_count", "posted_at_dt"], ascending=[False, False]
    )

    result: dict[str, dict[str, list[dict]]] = {}
    for kw in keywords:
        pat = _keyword_pattern(kw)
        mask = work["text_clean"].str.contains(pat, regex=True, na=False)
        hits = work[mask]
        by_week: dict[str, list[dict]] = {}
        for week_label, grp in hits.groupby("frame_label", sort=False):
            cell: list[dict] = []
            for r in grp.head(max_per_cell).itertuples():
                cell.append({
                    "post_id": r.post_id,
                    "account_id": r.account_id,
                    "platform": getattr(r, "platform", "unknown") or "unknown",
                    "posted_at": r.posted_at_dt.isoformat(),
                    "follower_count": int(getattr(r, "follower_count", 0) or 0),
                    "text": r.text,
                })
            if cell:
                by_week[week_label] = cell
        result[kw] = by_week
    return result


# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = REPO_ROOT / "data" / "01-normalize" / "synthetic_posts.jsonl"
DEFAULT_SPREAD = REPO_ROOT / "data" / "02-enrich" / "keyword_spread.json"
DEFAULT_ACCOUNTS = REPO_ROOT / "data" / "02-enrich" / "accounts.json"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "03-visualize" / "spread_bubbles.html"


def _pick_keywords(spread: dict, top_n: int, min_accounts: int) -> list[str]:
    candidates = [
        (kw, info) for kw, info in spread.items() if info["n_accounts"] >= min_accounts
    ]
    candidates.sort(key=lambda kv: -kv[1]["total_posts"])
    return [kw for kw, _ in candidates[:top_n]]


# HTML wrapper. The slider hides any point whose customdata[0] is below the
# threshold. Both main and trail traces carry customdata[0] = cumulative
# (the keyword's CURRENT-frame cumulative for trail points), so a filtered
# keyword vanishes together with its trail.
HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="utf-8">
  <title>Propagation des mots-clés</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
                   "Helvetica Neue", Arial, sans-serif;
      max-width: 1320px;
      margin: 0 auto;
      padding: 24px;
      color: #222;
    }}
    h1 {{
      font-size: 1.25em;
      margin: 0 0 16px 0;
      color: #333;
    }}
    .controls {{
      background: #f7f7f7;
      border: 1px solid #e2e2e2;
      padding: 14px 18px;
      border-radius: 6px;
      margin-bottom: 12px;
      display: flex;
      align-items: center;
      gap: 18px;
      flex-wrap: wrap;
    }}
    .controls label {{ font-size: 0.95em; color: #444; }}
    .controls input[type="range"] {{
      flex: 1; min-width: 280px; max-width: 480px;
    }}
    #thresholdValue {{
      font-weight: 600;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      min-width: 32px; display: inline-block; color: #1976d2;
    }}
    .meta {{
      font-size: 0.85em; color: #666; margin: 4px 0 14px 0;
    }}
    .meta code {{
      background: #eee; padding: 1px 5px; border-radius: 3px;
    }}
    #chart {{ min-height: 560px; }}
    /* Phase 3: side-by-side layout for the top row. The curves panel below
       stays full-width. Below 1100px viewport the grid collapses to a
       single column so the side panel stacks under the chart. */
    .dashboard-top {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) 340px;
      gap: 16px;
      align-items: stretch;
    }}
    @media (max-width: 1100px) {{
      .dashboard-top {{ grid-template-columns: 1fr; }}
    }}
    #post-panel {{
      border: 1px solid #e8e8e8;
      border-radius: 6px;
      background: #fbfbfc;
      padding: 12px 14px;
      min-height: 560px;
      max-height: 700px;
      overflow-y: auto;
      font-size: 13px;
      display: flex;
      flex-direction: column;
    }}
    #post-panel .panel-header {{
      border-bottom: 1px solid #ececec;
      padding-bottom: 8px;
      margin-bottom: 10px;
    }}
    #post-panel .panel-title {{
      font-weight: 600;
      color: #333;
      font-size: 14px;
    }}
    #post-panel .panel-subtitle {{
      font-size: 12px;
      color: #777;
      margin-top: 3px;
    }}
    #post-panel .panel-subtitle .field {{
      color: #1976d2;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }}
    #post-panel .panel-subtitle .empty {{
      color: #999; font-style: italic;
    }}
    #postList {{ flex: 1; }}
    #postList .placeholder {{
      color: #999;
      font-style: italic;
      padding: 14px 4px;
      font-size: 12.5px;
      line-height: 1.55;
    }}
    .post-card {{
      border: 1px solid #ececec;
      background: #fff;
      border-radius: 5px;
      padding: 9px 11px;
      margin-bottom: 8px;
      line-height: 1.45;
    }}
    .post-card .post-meta {{
      display: flex;
      align-items: center;
      gap: 7px;
      font-size: 11.5px;
      color: #555;
      margin-bottom: 5px;
      flex-wrap: wrap;
    }}
    .post-card .post-meta .handle {{
      font-weight: 600;
      color: #1f3a93;
    }}
    .post-card .post-meta .badge {{
      background: #eef1f5;
      color: #4a5666;
      border-radius: 3px;
      padding: 1px 6px;
      font-size: 10.5px;
      letter-spacing: 0.02em;
      text-transform: lowercase;
    }}
    .post-card .post-meta .followers {{
      color: #666;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }}
    .post-card .post-meta .when {{
      color: #999;
      margin-left: auto;
      font-size: 11px;
    }}
    .post-card .post-text {{
      color: #222;
      font-size: 12.5px;
    }}
    .post-card .post-text mark {{
      background: #fff3a3;
      color: inherit;
      padding: 0 1px;
      border-radius: 2px;
    }}
    #postList .panel-more {{
      font-size: 11.5px;
      color: #888;
      text-align: center;
      padding-top: 4px;
    }}
    #curves-wrap {{
      margin-top: 4px;
      border-top: 1px solid #eee;
      padding-top: 8px;
    }}
    #curves-header {{
      display: flex; justify-content: space-between; align-items: baseline;
      font-size: 0.85em; color: #555; margin-bottom: 2px;
    }}
    #curves-header strong {{ color: #333; }}
    #selectionPill {{
      display: inline-block;
      background: #eef4fc; color: #1976d2;
      border: 1px solid #d3e3f7;
      border-radius: 12px;
      padding: 1px 9px; font-size: 0.85em;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }}
    #selectionPill.empty {{
      background: #f5f5f5; color: #999; border-color: #e6e6e6;
    }}
    #clearPin {{
      margin-left: 6px;
      font-size: 0.78em; color: #1976d2; cursor: pointer;
      text-decoration: underline; user-select: none;
    }}
    #clearPin.hidden {{ visibility: hidden; }}
    #curves {{ min-height: 300px; }}
    #velocity-wrap {{
      margin-top: 6px;
      border-top: 1px solid #eee;
      padding-top: 8px;
    }}
    #velocity-header {{
      display: flex; justify-content: space-between; align-items: baseline;
      font-size: 0.85em; color: #555; margin-bottom: 2px;
    }}
    #velocity-header strong {{ color: #333; }}
    #velocity {{ min-height: 230px; }}
  </style>
  <script>{plotly_js}</script>
</head>
<body>
  <h1>Propagation des mots-clés à travers les comptes</h1>
  <div class="meta">
    Y : <code>{y_axis_label}</code> · Trail : <code>{trail_length}</code> sem. ·
    Décroissance : couleur fanée si la vélocité (Δposts/sem.) tombe à zéro ·
    Survolez ou cliquez un mot-clé pour relier les deux panneaux
  </div>
  <div class="controls">
    <label for="threshold">
      Afficher uniquement les mots-clés ayant atteint un cumul ≥
      <span id="thresholdValue">0</span> posts
    </label>
    <input type="range" id="threshold"
           min="0" max="{max_cumulative}" value="0" step="1">
  </div>
  <div class="dashboard-top">
    <div id="chart"></div>
    <aside id="post-panel">
      <div class="panel-header">
        <div class="panel-title">Top posts</div>
        <div class="panel-subtitle">
          Mot-clé : <span id="postPanelKw" class="field empty">aucun</span> ·
          Semaine : <span id="postPanelWeek" class="field empty">—</span>
        </div>
      </div>
      <div id="postList">
        <div class="placeholder">
          Survolez ou cliquez un mot-clé pour voir les posts qui l'ont fait grimper cette semaine.
        </div>
      </div>
    </aside>
  </div>

  <div id="curves-wrap">
    <div id="curves-header">
      <span><strong>Courbes d'adoption</strong> · même métrique Y, vue temporelle</span>
      <span>
        Sélection :
        <span id="selectionPill" class="empty">aucune</span>
        <span id="clearPin" class="hidden">détacher</span>
      </span>
    </div>
    <div id="curves"></div>
  </div>

  <div id="velocity-wrap">
    <div id="velocity-header">
      <span><strong>Vélocité hebdomadaire</strong> · Δposts/semaine, empilé par mot-clé</span>
      <span style="color:#888;">survol : détail par semaine</span>
    </div>
    <div id="velocity"></div>
  </div>

  <script>
    const figureData = {fig_json};
    const curvesData = {curves_fig_json};
    const velocityData = {velocity_fig_json};
    const postsByKwWeek = {posts_drilldown_json};
    const MAX_POSTS = {top_posts};
    const chartDiv = document.getElementById('chart');
    const curvesDiv = document.getElementById('curves');
    const velocityDiv = document.getElementById('velocity');

    // Phase 3 state: track which animation frame is currently visible so
    // the post panel can filter to that week.
    let currentFrameLabel = null;

    Plotly.newPlot(chartDiv, figureData.data, figureData.layout, {{responsive: true}})
      .then(function() {{
        if (figureData.frames && figureData.frames.length) {{
          Plotly.addFrames(chartDiv, figureData.frames);
        }}
        wireLinkedSelection();
      }});
    Plotly.newPlot(curvesDiv, curvesData.data, curvesData.layout, {{responsive: true}});
    Plotly.newPlot(velocityDiv, velocityData.data, velocityData.layout, {{responsive: true}});

    // After Plotly.addFrames, frames live at chartDiv._transitionData._frames,
    // NOT chartDiv.frames. The original Phase 1 code checked chartDiv.frames
    // (always undefined post-addFrames) and silently skipped frame updates,
    // meaning the threshold filter didn't carry across scrub. Fixed here.
    function chartFrames() {{
      return (chartDiv._transitionData && chartDiv._transitionData._frames) || [];
    }}

    // ---- Threshold filter (Phase 1, fixed for frame access) ------------
    function applyThresholdToTraces(traces, t) {{
      ensureBaseSizes(traces);
      traces.forEach(function(tr) {{
        if (!tr.customdata) return;
        if (tr._baseSize) {{
          tr.marker.size = tr._baseSize.map(function(s, i) {{
            var cd = tr.customdata[i];
            var cum = Array.isArray(cd) ? cd[0] : cd;
            return cum >= t ? s : 0;
          }});
        }}
        if (tr._baseText) {{
          tr.text = tr._baseText.map(function(txt, i) {{
            var cd = tr.customdata[i];
            var cum = Array.isArray(cd) ? cd[0] : cd;
            return cum >= t ? txt : "";
          }});
        }}
      }});
    }}
    function ensureBaseSizes(traces) {{
      traces.forEach(function(tr) {{
        if (tr.marker && Array.isArray(tr.marker.size) && !tr._baseSize) {{
          tr._baseSize = tr.marker.size.slice();
        }}
        if (Array.isArray(tr.text) && !tr._baseText) {{
          tr._baseText = tr.text.slice();
        }}
      }});
    }}
    function applyThreshold(t) {{
      document.getElementById('thresholdValue').textContent = t;
      applyThresholdToTraces(chartDiv.data, t);
      Plotly.redraw(chartDiv);
      chartFrames().forEach(function(frame) {{
        applyThresholdToTraces(frame.data, t);
      }});
    }}
    document.getElementById('threshold').addEventListener('input', function(e) {{
      applyThreshold(parseInt(e.target.value));
    }});

    // ---- Phase 2: linked selection -------------------------------------
    // Selection state. hoveredKw is ephemeral; pinnedKw persists across hovers.
    // Effective selection = hoveredKw || pinnedKw.
    let hoveredKw = null;
    let pinnedKw = null;
    const DIM_BUBBLE_OPACITY = 0.18;
    const DIM_CURVE_OPACITY  = 0.12;
    const FULL_CURVE_OPACITY = 1.0;
    const DEFAULT_CURVE_OPACITY = 0.85;  // matches build_curves_figure

    function effective() {{ return hoveredKw || pinnedKw; }}

    // Bubble panel: the main trace (data[1]) contains every keyword as a
    // separate point. Per-point opacity is the lever. Apply to current
    // traces AND every frame so the highlight survives scrubbing.
    function bubbleOpacitiesFor(trace, target) {{
      if (!Array.isArray(trace.text)) return undefined;
      return trace.text.map(function(t) {{
        return (!target || t === target) ? 1.0 : DIM_BUBBLE_OPACITY;
      }});
    }}
    function applyBubbleHighlight(target) {{
      chartDiv.data.forEach(function(tr) {{
        if (Array.isArray(tr.text) && tr.marker) {{
          tr.marker.opacity = bubbleOpacitiesFor(tr, target);
        }}
      }});
      chartFrames().forEach(function(frame) {{
        frame.data.forEach(function(tr) {{
          if (Array.isArray(tr.text) && tr.marker) {{
            tr.marker.opacity = bubbleOpacitiesFor(tr, target);
          }}
        }});
      }});
      Plotly.redraw(chartDiv);
    }}

    // Curves panel: one trace per keyword. Per-trace opacity via restyle.
    function applyCurvesHighlight(target) {{
      const ops = curvesDiv.data.map(function(tr) {{
        if (!target) return DEFAULT_CURVE_OPACITY;
        return tr.name === target ? FULL_CURVE_OPACITY : DIM_CURVE_OPACITY;
      }});
      // Also bump the highlighted line's width.
      const widths = curvesDiv.data.map(function(tr) {{
        if (!target) return tr.mode && tr.mode.indexOf('lines') >= 0 ? 2.2 : 0;
        return tr.name === target ? 3.4 : (tr.mode && tr.mode.indexOf('lines') >= 0 ? 1.5 : 0);
      }});
      Plotly.restyle(curvesDiv, {{'opacity': ops, 'line.width': widths}});
    }}

    // Velocity panel: stacked bands, one trace per keyword. Same join-key
    // pattern (tr.name === keyword). Plotly's trace.opacity isn't honored
    // for stacked-Scatter fills (the DOM doesn't pick it up), so we go
    // direct: parse each band's fillcolor (a #rrggbb hex emitted by the
    // server) and swap to an rgba with the desired alpha.
    const VEL_DEFAULT_ALPHA = 0.55;
    const VEL_FULL_ALPHA    = 0.95;
    const VEL_DIM_ALPHA     = 0.08;
    function _withAlpha(color, alpha) {{
      // Accepts '#rrggbb' or 'rgba(r,g,b,a)' (in case Plotly normalised it).
      let r, g, b;
      if (color.startsWith('#')) {{
        const h = color.slice(1);
        r = parseInt(h.slice(0,2), 16);
        g = parseInt(h.slice(2,4), 16);
        b = parseInt(h.slice(4,6), 16);
      }} else if (color.startsWith('rgb')) {{
        const inner = color.slice(color.indexOf('(') + 1, color.indexOf(')'));
        const parts = inner.split(',').map(function(s) {{ return parseFloat(s.trim()); }});
        r = parts[0] | 0; g = parts[1] | 0; b = parts[2] | 0;
      }} else {{
        return color;
      }}
      return 'rgba(' + r + ',' + g + ',' + b + ',' + alpha.toFixed(3) + ')';
    }}
    // Cache base colors on first call (Plotly normalises hex to rgba after
    // the first restyle so we'd lose the canonical hue if we re-parsed).
    function _ensureVelBaseColors() {{
      velocityDiv.data.forEach(function(tr) {{
        if (!tr._baseFill && tr.line && tr.line.color) {{
          tr._baseFill = tr.line.color;
        }}
      }});
    }}
    function applyVelocityHighlight(target) {{
      _ensureVelBaseColors();
      const fcs = velocityDiv.data.map(function(tr) {{
        const base = tr._baseFill || tr.fillcolor;
        const alpha = !target ? VEL_DEFAULT_ALPHA
                    : (tr.name === target ? VEL_FULL_ALPHA : VEL_DIM_ALPHA);
        return _withAlpha(base, alpha);
      }});
      Plotly.restyle(velocityDiv, {{'fillcolor': fcs}});
    }}

    function refreshPill() {{
      const eff = effective();
      const pill = document.getElementById('selectionPill');
      const clear = document.getElementById('clearPin');
      if (eff) {{
        pill.textContent = eff;
        pill.classList.remove('empty');
      }} else {{
        pill.textContent = 'aucune';
        pill.classList.add('empty');
      }}
      // The "détacher" affordance only appears when pinned.
      if (pinnedKw) clear.classList.remove('hidden');
      else clear.classList.add('hidden');
    }}

    // ---- Phase 3: drill-down post panel --------------------------------
    function escapeHtml(s) {{
      return String(s)
        .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
    }}
    // Escape regex metacharacters in the keyword before building the
    // highlight regex. The dataset is French — accented characters must
    // be preserved as-is (no \b word boundary, which doesn't grok Unicode
    // in older JS engines; we substring-match case-insensitively instead).
    function escapeRegex(s) {{
      return String(s).replace(/[.*+?^${{}}()|[\\]\\\\]/g, '\\\\$&');
    }}
    function formatFollowers(n) {{
      if (n >= 1_000_000) return (n / 1_000_000).toFixed(1).replace(/\\.0$/, '') + 'M';
      if (n >= 1_000)     return (n / 1_000).toFixed(n >= 10_000 ? 0 : 1).replace(/\\.0$/, '') + 'k';
      return String(n);
    }}
    function formatPostDate(iso) {{
      // Compact "Sun 13 Apr · 14:32" — enough context without dominating the card.
      const d = new Date(iso);
      if (isNaN(d.getTime())) return iso;
      const opts = {{day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit'}};
      return d.toLocaleString('fr-FR', opts);
    }}
    function renderPostCard(post, keyword) {{
      const re = new RegExp('(' + escapeRegex(keyword) + ')', 'gi');
      const textHtml = escapeHtml(post.text).replace(re, '<mark>$1</mark>');
      return (
        '<div class="post-card">' +
          '<div class="post-meta">' +
            '<span class="handle">' + escapeHtml(post.account_id) + '</span>' +
            '<span class="badge">' + escapeHtml(post.platform) + '</span>' +
            '<span class="followers">' + formatFollowers(post.follower_count) + ' fol.</span>' +
            '<span class="when">' + escapeHtml(formatPostDate(post.posted_at)) + '</span>' +
          '</div>' +
          '<div class="post-text">' + textHtml + '</div>' +
        '</div>'
      );
    }}
    function renderPostPanel() {{
      const kw = effective();
      const kwSpan   = document.getElementById('postPanelKw');
      const weekSpan = document.getElementById('postPanelWeek');
      const list     = document.getElementById('postList');

      if (!kw) {{
        kwSpan.textContent = 'aucun'; kwSpan.classList.add('empty');
        weekSpan.textContent = '—';   weekSpan.classList.add('empty');
        list.innerHTML = (
          '<div class="placeholder">' +
          "Survolez ou cliquez un mot-clé pour voir les posts qui l'ont fait grimper cette semaine." +
          '</div>'
        );
        return;
      }}

      kwSpan.textContent = kw;          kwSpan.classList.remove('empty');
      const wk = currentFrameLabel || '—';
      weekSpan.textContent = wk;        weekSpan.classList.remove('empty');

      const cell = (postsByKwWeek[kw] || {{}})[wk] || [];
      if (cell.length === 0) {{
        list.innerHTML = (
          '<div class="placeholder">Aucun post avec « ' + escapeHtml(kw) +
          ' » durant la semaine du ' + escapeHtml(wk) + '.</div>'
        );
        return;
      }}
      const shown = cell.slice(0, MAX_POSTS);
      const cards = shown.map(function(p) {{ return renderPostCard(p, kw); }}).join('');
      const moreNote = (cell.length > shown.length)
        ? '<div class="panel-more">… +' + (cell.length - shown.length) + ' autres posts cette semaine</div>'
        : '';
      list.innerHTML = cards + moreNote;
    }}

    function applyHighlight() {{
      const eff = effective();
      applyBubbleHighlight(eff);
      applyCurvesHighlight(eff);
      applyVelocityHighlight(eff);
      refreshPill();
      renderPostPanel();
    }}

    function setHovered(kw) {{ hoveredKw = kw; applyHighlight(); }}
    function setPinned(kw) {{
      pinnedKw = (pinnedKw === kw) ? null : kw;
      applyHighlight();
    }}

    // Extract the keyword from a Plotly event. Bubble points carry it as
    // `.text`; curves traces carry it as `.data.name`.
    function kwFromBubbleEvent(ev)  {{
      return (ev && ev.points && ev.points[0] && ev.points[0].text) || null;
    }}
    function kwFromCurveEvent(ev) {{
      return (ev && ev.points && ev.points[0] && ev.points[0].data && ev.points[0].data.name) || null;
    }}

    function wireLinkedSelection() {{
      chartDiv.on('plotly_hover',   function(e) {{ var k = kwFromBubbleEvent(e); if (k) setHovered(k); }});
      chartDiv.on('plotly_unhover', function()  {{ setHovered(null); }});
      chartDiv.on('plotly_click',   function(e) {{ var k = kwFromBubbleEvent(e); if (k) setPinned(k); }});

      curvesDiv.on('plotly_hover',   function(e) {{ var k = kwFromCurveEvent(e); if (k) setHovered(k); }});
      curvesDiv.on('plotly_unhover', function()  {{ setHovered(null); }});
      curvesDiv.on('plotly_click',   function(e) {{ var k = kwFromCurveEvent(e); if (k) setPinned(k); }});

      // Velocity panel uses the same point->trace.name extraction as the
      // curves panel; both have one trace per keyword.
      velocityDiv.on('plotly_hover',   function(e) {{ var k = kwFromCurveEvent(e); if (k) setHovered(k); }});
      velocityDiv.on('plotly_unhover', function()  {{ setHovered(null); }});
      velocityDiv.on('plotly_click',   function(e) {{ var k = kwFromCurveEvent(e); if (k) setPinned(k); }});

      // Playhead sync: when the bubble panel's animation changes frame
      // (slider drag or play button), move the curves' vertical line.
      // Frame names are "DD Mon YYYY" English-locale strings — Chrome
      // parses them, but the ES spec doesn't require it, so we parse
      // manually for cross-browser safety.
      const MONTHS = {{Jan:0,Feb:1,Mar:2,Apr:3,May:4,Jun:5,Jul:6,Aug:7,Sep:8,Oct:9,Nov:10,Dec:11}};
      function parseFrameDate(name) {{
        if (!name) return null;
        const parts = name.split(' ');
        if (parts.length !== 3) return null;
        const m = MONTHS[parts[1]];
        if (m === undefined) return null;
        const d = parseInt(parts[0], 10);
        const y = parseInt(parts[2], 10);
        if (!isFinite(d) || !isFinite(y)) return null;
        return new Date(Date.UTC(y, m, d));
      }}
      chartDiv.on('plotly_animatingframe', function(ev) {{
        const name = ev && ev.name;
        if (!name) return;
        currentFrameLabel = name;
        const when = parseFrameDate(name);
        if (when) {{
          const iso = when.toISOString();
          Plotly.relayout(curvesDiv,   {{ 'shapes[0].x0': iso, 'shapes[0].x1': iso }});
          Plotly.relayout(velocityDiv, {{ 'shapes[0].x0': iso, 'shapes[0].x1': iso }});
        }}
        // Re-render the post panel: the visible week changed, so if a
        // keyword is selected the top posts for THIS week may differ.
        renderPostPanel();
      }});

      document.getElementById('clearPin').addEventListener('click', function() {{
        pinnedKw = null; applyHighlight();
      }});

      // Initialise currentFrameLabel from the first frame so the panel
      // can show "semaine du <date>" before any animation has run.
      const frames = chartFrames();
      if (frames.length) currentFrameLabel = frames[0].name;

      refreshPill();
      renderPostPanel();
    }}
  </script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage 3b Phase 1: enhanced bubble chart with trails, "
        "velocity decay, follower-weighted reach, and platform symbols."
    )
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--spread", type=Path, default=DEFAULT_SPREAD)
    ap.add_argument("--accounts", type=Path, default=DEFAULT_ACCOUNTS,
                    help="Path to accounts.json from Stage 1/2 (optional). "
                         "When present, weighted_reach uses point-in-time "
                         "follower counts from follower_history; otherwise "
                         "the visualizer derives the same metadata from the "
                         "JSONL.")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--min-accounts", type=int, default=1)
    ap.add_argument("--top-n", type=int, default=15)
    ap.add_argument(
        "--keywords",
        help="Comma-separated keywords. Overrides --top-n / --min-accounts.",
    )
    ap.add_argument("--frame-duration", type=int, default=600,
                    help="Milliseconds per animation frame.")
    ap.add_argument("--trail-length", type=int, default=4,
                    help="Number of past frames shown as a fading trail.")
    ap.add_argument("--velocity-window", type=int, default=3,
                    help="Rolling window (weeks) for the decay metric.")
    ap.add_argument(
        "--y-metric",
        choices=["weighted_reach", "n_accounts_active"],
        default="weighted_reach",
        help="Y axis: follower-weighted reach (default) or raw account count.",
    )
    ap.add_argument("--top-posts", type=int, default=5,
                    help="Posts shown in the drill-down side panel per "
                         "(keyword, week) cell. Set to 0 to disable the "
                         "live panel hint, though the panel still renders.")
    args = ap.parse_args()

    if not args.input.exists():
        raise SystemExit(f"Input file not found: {args.input}")
    if not args.spread.exists():
        raise SystemExit(f"Spread file not found: {args.spread}")

    df = load_posts(args.input)
    spread = json.loads(args.spread.read_text(encoding="utf-8"))
    accounts = load_accounts(args.accounts)
    if accounts:
        logging.info("Using %s for account metadata (%d accounts, point-in-time reach).",
                     args.accounts, len(accounts))
    else:
        logging.info("No accounts sidecar at %s; deriving account metadata from JSONL.",
                     args.accounts)

    if args.keywords:
        keywords = [k.strip() for k in args.keywords.split(",") if k.strip()]
    else:
        keywords = _pick_keywords(spread, args.top_n, args.min_accounts)
    if not keywords:
        raise SystemExit("No keywords selected; nothing to plot.")

    logging.info("Animating %d keywords: %s", len(keywords), keywords)
    bubble_df = build_bubble_frames(
        df, keywords,
        accounts=accounts,
        velocity_window=args.velocity_window,
    )
    if bubble_df.empty:
        raise SystemExit("No matching posts found.")
    bubble_df = bubble_df.sort_values("frame_week").reset_index(drop=True)

    fig = build_figure(
        bubble_df,
        y_metric=args.y_metric,
        trail_length=args.trail_length,
        frame_duration=args.frame_duration,
    )

    max_cumulative = int(bubble_df["cumulative"].max())
    y_axis_label = {
        "weighted_reach": "Reach pondéré (somme des followers)",
        "n_accounts_active": "Nombre de comptes ayant adopté",
    }[args.y_metric]

    curves_fig = build_curves_figure(
        bubble_df,
        y_metric=args.y_metric,
        y_axis_label=y_axis_label,
    )
    velocity_fig = build_velocity_figure(bubble_df)

    posts_drilldown = prepare_posts_drilldown(df, keywords)
    n_drill_cells = sum(len(v) for v in posts_drilldown.values())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    html = HTML_TEMPLATE.format(
        plotly_js=get_plotlyjs(),
        fig_json=pio.to_json(fig),
        curves_fig_json=pio.to_json(curves_fig),
        velocity_fig_json=pio.to_json(velocity_fig),
        posts_drilldown_json=json.dumps(posts_drilldown, ensure_ascii=False),
        top_posts=max(args.top_posts, 1),
        max_cumulative=max_cumulative,
        y_axis_label=y_axis_label,
        trail_length=args.trail_length,
    )
    args.output.write_text(html, encoding="utf-8")
    logging.info(
        "Wrote %s (%d frames, %d keywords, trail=%d, y=%s, slider max=%d, "
        "drill cells=%d, top-posts=%d)",
        args.output,
        bubble_df["frame_week"].nunique(),
        len(keywords),
        args.trail_length,
        args.y_metric,
        max_cumulative,
        n_drill_cells,
        args.top_posts,
    )


if __name__ == "__main__":
    main()
