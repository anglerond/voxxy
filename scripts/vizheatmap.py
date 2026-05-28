"""
Stage 3c (Phase 4): Static Dash heatmap of keyword spread.


  Y axis : keywords, sorted by total_posts (highest volume at top)
  X axis : weeks (chronological, earliest -> most recent)
  Color  : number of posts that week for that keyword

Run:
  pip install dash plotly
  python heatmap_app.py
  # then open http://127.0.0.1:8050
"""

import json
from pathlib import Path

import plotly.graph_objects as go
from dash import Dash, dcc, html

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = REPO_ROOT / "data" / "03-visualize" / "heatmap.html"

DATA_PATH = REPO_ROOT / "data" / "02-enrich" / "keyword_spread.json"
with DATA_PATH.open(encoding="utf-8") as f:
    raw = json.load(f)

# Drop keywords with no activity
keywords_data = {k: v for k, v in raw.items() if v.get("total_posts", 0) > 0}

# Sort keywords by total_posts descending (highest volume at the top of the Y axis)
sorted_keywords = sorted(
    keywords_data.items(), key=lambda kv: kv[1]["total_posts"], reverse=True
)
y_labels = [f"{k}  ({v['total_posts']})" for k, v in sorted_keywords]

# Collect all weeks across all keywords, sort chronologically
all_weeks = sorted({
    w["week_starting"]
    for v in keywords_data.values()
    for w in v.get("weekly_volume", [])
})

# Build the Z matrix: rows = keywords, cols = weeks
z_matrix = []
for _, v in sorted_keywords:
    weekly = {w["week_starting"]: w["post_count"] for w in v.get("weekly_volume", [])}
    z_matrix.append([weekly.get(week, 0) for week in all_weeks])

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
fig = go.Figure(
    data=go.Heatmap(
        z=z_matrix,
        x=all_weeks,
        y=y_labels,
        colorscale="YlOrRd",
        hovertemplate="Keyword: %{y}<br>Week: %{x}<br>Posts: %{z}<extra></extra>",
        colorbar={"title": "Posts / week"},
        xgap=1,
        ygap=1,
    )
)

fig.update_layout(
    title="Keyword volume over time",
    xaxis_title="Week",
    yaxis_title="Keyword (total posts)",
    yaxis={"autorange": "reversed"},  # highest volume on top
    height=max(400, 22 * len(y_labels) + 150),
    margin={"l": 180, "r": 40, "t": 70, "b": 80},
    template="plotly_white",
)

# ---------------------------------------------------------------------------
# Dash app
# ---------------------------------------------------------------------------
app = Dash(__name__)
app.title = "Keyword spread heatmap"

app.layout = html.Div(
    style={"fontFamily": "system-ui, sans-serif", "maxWidth": "1200px", "margin": "0 auto", "padding": "20px"},
    children=[
        html.H1("Keyword spread"),
        html.P(
            f"{len(sorted_keywords)} keywords across {len(all_weeks)} weeks "
            f"({all_weeks[0]} → {all_weeks[-1]})."
        ),
        dcc.Graph(figure=fig),
    ],
)

if __name__ == "__main__":
    app.run(debug=False)
