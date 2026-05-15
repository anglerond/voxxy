"""
Stage 3a: visualize keyword propagation across accounts over time.

Reads:
    - <repo>/data/synthetic_posts.jsonl     (raw post timeline)
    - <repo>/outputs/keyword_spread.json    (which keywords to plot)

Writes:
    - <repo>/outputs/spread_timeline.html   (self-contained HTML, offline-OK)

The chart: small multiples, one panel per keyword, X = week, Y = cumulative
post count, one line per account, colors consistent across panels.

Why cumulative rather than weekly raw count: the slope at any point gives
the velocity, the first non-zero point gives the adoption time, and the
final value gives the total volume. All three are what "propagation"
means, and they're visible from a single line shape.

Defaults plot the top-12 multi-account keywords (those appearing in 2+
accounts), ordered by total post count. Override with --keywords to
force a specific list, or --top-n / --min-accounts to retune filtering.
"""
from __future__ import annotations
import argparse
import json
import logging
import re
from pathlib import Path

import pandas as pd
import plotly.express as px

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


# Same cleaning + matching policy as extract_keywords.py. Inlined here so
# the viz script doesn't have to import the analysis stack.
URL_RE = re.compile(r"https?://\S+")
MENTION_RE = re.compile(r"(?<!\w)@\w+")


def clean(text: str) -> str:
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    return " ".join(text.split())


def _keyword_pattern(kw: str) -> re.Pattern[str]:
    """Word-boundary match for single words; substring for multi-word phrases."""
    if " " in kw or "-" in kw:
        return re.compile(re.escape(kw), re.IGNORECASE)
    return re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE)


def load_posts(path: Path) -> pd.DataFrame:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    df = pd.DataFrame(rows)
    df["text_clean"] = df["text"].map(clean)
    df["posted_at_dt"] = pd.to_datetime(df["posted_at"], utc=True)
    return df


def cumulative_by_account(df: pd.DataFrame, keywords: list[str]) -> pd.DataFrame:
    """
    Build a long-form table: (keyword, account_id, week, cumulative) rows.

    For each keyword × account, we fill in zero-count weeks so the line
    stays flat between activity instead of jumping ahead in time. This
    makes the "originator alone for N weeks" pattern visually obvious.
    """
    if not keywords:
        return pd.DataFrame(columns=["keyword", "account_id", "week", "cumulative"])

    # Global week range, so all keywords share the same X axis.
    # Strip the UTC timezone before period conversion to silence the
    # "drops timezone" warning and to keep downstream dtypes consistent.
    df = df.copy()
    df["posted_at_dt"] = df["posted_at_dt"].dt.tz_localize(None)
    df["week"] = df["posted_at_dt"].dt.to_period("W").dt.start_time
    # Build the week axis from df["week"] itself so the anchor matches
    # exactly (date_range with freq="W-..." uses a different anchor day
    # than period.start_time, which would zero out every reindex cell).
    weeks_index = pd.date_range(df["week"].min(), df["week"].max(), freq="7D")
    accounts = sorted(df["account_id"].unique())

    pieces: list[pd.DataFrame] = []
    for kw in keywords:
        pat = _keyword_pattern(kw)
        mask = df["text_clean"].str.contains(pat, regex=True, na=False)
        hits = df.loc[mask, ["account_id", "week"]]
        if hits.empty:
            continue
        weekly = hits.groupby(["account_id", "week"]).size().rename("count")
        # Reindex on the full (account × week) grid so missing cells become 0
        idx = pd.MultiIndex.from_product([accounts, weeks_index],
                                         names=["account_id", "week"])
        weekly = weekly.reindex(idx, fill_value=0).reset_index()
        weekly["cumulative"] = (
            weekly.sort_values(["account_id", "week"])
                  .groupby("account_id")["count"]
                  .cumsum()
        )
        # Drop accounts that never used the keyword — they'd just be flat 0
        nonzero_accts = (
            weekly.groupby("account_id")["count"].sum().loc[lambda s: s > 0].index
        )
        weekly = weekly[weekly["account_id"].isin(nonzero_accts)]
        weekly["keyword"] = kw
        pieces.append(weekly)
    return (pd.concat(pieces, ignore_index=True)
            if pieces else
            pd.DataFrame(columns=["keyword", "account_id", "week", "cumulative"]))


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = REPO_ROOT / "data" / "synthetic_posts.jsonl"
DEFAULT_SPREAD = REPO_ROOT / "outputs" / "keyword_spread.json"
DEFAULT_OUTPUT = REPO_ROOT / "outputs" / "spread_timeline.html"


def _pick_keywords(spread: dict, top_n: int, min_accounts: int) -> list[str]:
    """Default policy: multi-account keywords, ordered by total post count."""
    candidates = [
        (kw, info) for kw, info in spread.items()
        if info["n_accounts"] >= min_accounts
    ]
    candidates.sort(key=lambda kv: -kv[1]["total_posts"])
    return [kw for kw, _ in candidates[:top_n]]


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage 3a: render keyword propagation as an HTML chart."
    )
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                    help=f"Posts JSONL (default: {DEFAULT_INPUT})")
    ap.add_argument("--spread", type=Path, default=DEFAULT_SPREAD,
                    help=f"keyword_spread.json (default: {DEFAULT_SPREAD})")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                    help=f"HTML output file (default: {DEFAULT_OUTPUT})")
    ap.add_argument("--min-accounts", type=int, default=2,
                    help="Only chart keywords appearing in this many accounts.")
    ap.add_argument("--top-n", type=int, default=12,
                    help="At most this many keywords (ranked by total posts).")
    ap.add_argument("--keywords",
                    help="Comma-separated keywords to chart. Overrides "
                         "--top-n and --min-accounts.")
    args = ap.parse_args()

    if not args.input.exists():
        raise SystemExit(f"Input file not found: {args.input}")
    if not args.spread.exists():
        raise SystemExit(f"Spread file not found: {args.spread}. "
                         "Run extract_keywords.py first.")

    df = load_posts(args.input)
    spread = json.loads(args.spread.read_text(encoding="utf-8"))

    if args.keywords:
        keywords = [k.strip() for k in args.keywords.split(",") if k.strip()]
    else:
        keywords = _pick_keywords(spread, args.top_n, args.min_accounts)

    if not keywords:
        raise SystemExit("No keywords match the filters; nothing to plot.")

    logging.info("Plotting %d keywords: %s", len(keywords), keywords)
    chart_df = cumulative_by_account(df, keywords)
    if chart_df.empty:
        raise SystemExit("No matching posts found for the chosen keywords.")

    # Layout: 3 facets per row, ~220px per row
    n_cols = 3
    n_rows = (len(keywords) + n_cols - 1) // n_cols

    fig = px.line(
        chart_df,
        x="week", y="cumulative",
        color="account_id",
        facet_col="keyword",
        facet_col_wrap=n_cols,
        category_orders={"keyword": keywords},  # preserve our ranking
        markers=True,
        height=max(360, 220 * n_rows + 100),
        title="Propagation des mots-clés à travers les comptes (cumulatif)",
        labels={
            "week": "Semaine",
            "cumulative": "Posts cumulés",
            "account_id": "Compte",
            "keyword": "Mot-clé",
        },
    )
    # Strip the "keyword=" prefix from each facet title
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=", 1)[-1]))
    # Each facet gets its own y-scale — keywords vary wildly in volume
    fig.update_yaxes(matches=None, showticklabels=True)
    fig.update_layout(
        legend_orientation="h",
        legend_yanchor="bottom", legend_y=-0.08,
        margin=dict(l=40, r=20, t=80, b=40),
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # include_plotlyjs="inline" makes the HTML self-contained (~3MB) so it
    # works offline. Use "cdn" if you'd rather have a tiny file that
    # fetches plotly.js from a CDN at view time.
    fig.write_html(args.output, include_plotlyjs="inline")
    logging.info("Wrote %s (%d facets, %d rows)", args.output,
                 len(keywords), n_rows)


if __name__ == "__main__":
    main()
