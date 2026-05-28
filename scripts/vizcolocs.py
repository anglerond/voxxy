"""
Dash dashboard for stage-1 colocations.

Reads the JSON artifacts produced by topics.py and renders:

  - Left  : horizontal bar chart of top-term document frequencies,
            colour-coded by topic.
  - Right : on click of a term:
              * top panel:    collocations grouped by account, then
                              the actual posts where each bigram and
                              the topic co-occur, with PERSON entities
                              and @-mentions highlighted inline.
              * bottom panel: every post in the corpus containing the
                              clicked term, also with PERSON / mention
                              highlighting.

PERSON spans (kind="person") are highlighted with a yellow background;
@-mentions (kind="mention") with light blue. Both come from
person_spans fields written by topics.py / ner.py.

Run:
    python scripts/dashboard.py --indir data/02-enrich
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import plotly.express as px
import pandas as pd
from dash import ALL, Dash, Input, Output, State, dcc, html


# --- Artifact loading ------------------------------------------------------

def load_artifacts(indir: Path) -> dict:
    """Load the three JSON artifacts the dashboard needs.

    :param indir: Directory written by topics.py. Must contain
                  ``term_frequencies.json``, ``topic_collocations.json``,
                  and ``term_posts.json``.
    :returns: ``{"frequencies", "collocations", "term_posts"}``.
    :raises SystemExit: If any required artifact is missing.
    """
    def _read(name: str):
        path = indir / name
        if not path.exists():
            raise SystemExit(
                f"Missing artifact: {path}. Run topics.py first.")
        return json.loads(path.read_text(encoding="utf-8"))

    return {
        "frequencies": _read("term_frequencies.json"),
        "collocations": _read("topic_collocations.json"),
        "term_posts": _read("term_posts.json"),
    }


# --- Highlight rendering ---------------------------------------------------

PERSON_STYLE = {
    "backgroundColor": "#fff3a8",
    "padding": "0 2px",
    "borderRadius": "2px",
}
MENTION_STYLE = {
    "backgroundColor": "#cfe5ff",
    "padding": "0 2px",
    "borderRadius": "2px",
}


def render_text_with_spans(text: str, spans: list[dict]):
    """Render ``text`` with PERSON and @-mention spans highlighted.

    Walks the spans left-to-right (they arrive sorted, non-overlapping
    from ner.extract_spans_for_texts) and emits a sequence of plain
    strings and styled ``html.Span``s. PERSON entities get a yellow
    background; @-mentions get a light blue background. The two signal
    types stay visually separable.

    Falls back to plain text when ``spans`` is empty.

    :param text: The post text to render. Span offsets index into this
                 string and MUST come from the same string topics.py
                 fed to the NER pass (the raw ``text`` column, not
                 ``text_clean``).
    :param spans: List of ``{start, end, text, kind}`` dicts. Malformed
                  spans (out of bounds, overlapping the previous one)
                  are silently skipped — defensive, since the JSON is
                  user-editable on disk.
    :returns: Either the plain string (when no highlighting applies) or
              a list of strings and ``html.Span`` elements suitable for
              passing as a Dash component's ``children``.
    """
    if not spans:
        return text
    out: list = []
    cursor = 0
    for s in spans:
        start, end = s["start"], s["end"]
        if start < cursor or end > len(text) or start >= end:
            continue
        if start > cursor:
            out.append(text[cursor:start])
        style = (PERSON_STYLE if s.get("kind") == "person"
                 else MENTION_STYLE)
        out.append(html.Span(text[start:end], style=style,
                             title=s.get("kind", "")))
        cursor = end
    if cursor < len(text):
        out.append(text[cursor:])
    return out


def render_post_block(p: dict) -> html.Div:
    """Render one post: header with account/platform/id, then the text
    with highlighted spans, then a horizontal rule.

    Used by both the collocations panel (per-bigram post lists) and the
    bottom panel (all posts containing a term).
    """
    return html.Div([
        html.B(f"{p['account_id']} ({p['platform']}) — {p['post_id']}"),
        html.P(
            render_text_with_spans(p["text"], p.get("person_spans", [])),
            style={"whiteSpace": "pre-wrap"},
        ),
        html.Hr(style={"margin": "4px 0"}),
    ])


# --- Figure / panel builders -----------------------------------------------

def build_freq_figure(
    frequencies: list[dict],
    max_topics: int | None = None,
) -> tuple:
    """Faceted horizontal bar chart of term document frequencies,
    grouped by topic.

    Each topic gets its own facet row, with the topic label rendered
    as the facet annotation on the right. Inside a row, the topic's
    top terms are drawn as horizontal bars sorted by frequency.

    :param frequencies: term_frequencies.json contents.
    :param max_topics: If set, show only the N most prominent topics
                       (by total term frequency) on the chart. The
                       right panel still surfaces all topics — this
                       only affects the chart's readability when
                       BERTopic produced many small topics. Default
                       ``None`` means show everything.

    :returns: ``(figure, term_to_topic, topic_anchor, bar_step)``.
              ``topic_anchor`` maps each topic_id to that topic's
              most-frequent term's y-label (used by the topic-jump
              scroll callback).
    """
    if not frequencies:
        return px.bar(title="(no terms — did topics.py run?)"), {}, {}, 24

    df = pd.DataFrame(frequencies)

    # Order topics by total frequency descending; optionally cap.
    topic_totals = (df.groupby(["topic_id", "label"])["frequency"]
                      .sum().reset_index()
                      .sort_values("frequency", ascending=False))
    if max_topics is not None:
        topic_totals = topic_totals.head(max_topics)
        df = df[df["topic_id"].isin(topic_totals["topic_id"])]
    topic_order = topic_totals["label"].tolist()

    # Inside each facet, terms ordered by frequency ascending so
    # plotly's bottom-up draw renders them descending visually.
    df = df.sort_values(["topic_id", "frequency"],
                        ascending=[True, True])
    df["y_label"] = df["term"] + "  ·  " + df["label"]
    y_order = df["y_label"].tolist()

    # Per-bar vertical budget. With bargap=0.45 (set below), this
    # leaves the bar itself at ~16-17px and the rest as whitespace.
    # Bumped from the previous 24 to give bars more breathing room
    # between rows.
    bar_step = 32

    n_facets = df["label"].nunique()
    # Plotly enforces facet_row_spacing <= 1 / (rows - 1). With the
    # right-hand annotation strip hidden, there's nothing visually
    # separating facets, so we want a *small* gap — just enough to
    # signal a topic boundary, not a wasted band of whitespace.
    # Significantly tighter than the previous default.
    if n_facets > 1:
        ceiling = 1.0 / (n_facets - 1)
        facet_spacing = min(0.008, ceiling * 0.7)
        facet_spacing = max(facet_spacing, 0.001)
    else:
        facet_spacing = 0.008

    fig = px.bar(
        df,
        x="frequency",
        y="y_label",
        facet_row="label",
        facet_row_spacing=facet_spacing,
        orientation="h",
        color="label",
        category_orders={
            "label": topic_order,
            "y_label": y_order,
        },
        labels={"frequency": "documents containing term",
                "y_label": "", "label": "topic"},
        title="Top-term document frequency by topic",
    )

    # Height: bar_step per term + a smaller per-facet overhead now
    # that there's no annotation strip to budget for.
    n_rows_total = len(df)
    facet_overhead = 12 * n_facets
    fig.update_layout(
        height=max(400, bar_step * n_rows_total + facet_overhead + 80),
        margin={"l": 220, "r": 20, "t": 50, "b": 40},
        showlegend=False,
        # bargap controls space between bars within a facet. Higher
        # = more breathing room around each bar. ~0.45 reads as
        # generously spaced without making bars feel thin.
        bargap=0.45,
    )
    fig.update_yaxes(matches=None, showticklabels=True)
    fig.update_xaxes(matches="x")
    # Render facet annotations as transparent text rather than
    # hiding them. The user doesn't see them (the topic identity is
    # already carried inline in each y-tick "term  ·  topic label"),
    # but they stay in the rendered DOM at the correct vertical
    # position for each facet. That matters because the clientside
    # scroll-to-topic callback finds its target by matching
    # annotation text — annotations are unique per facet, whereas
    # y-tick text isn't (the same term can appear in multiple
    # topics' facets, so anchoring on tick text could land on the
    # wrong row). Strip the "label=" prefix that plotly prepends
    # before colour-zeroing, so the annotation textContent matches
    # the topic label exactly.
    fig.for_each_annotation(
        lambda a: a.update(
            text=a.text.split("=", 1)[-1],
            font={"color": "rgba(0,0,0,0)"},
        )
    )

    term_to_topic = dict(zip(df["y_label"], df["topic_id"]))
    # topic_anchor maps topic_id -> the topic's label text. The JS
    # scroll callback finds the matching facet annotation in the DOM
    # by textContent and scrolls to it. Anchoring on the annotation
    # (not on a tick) means the same term repeating across topics
    # can't cause the scroll to land in the wrong facet — there's
    # exactly one annotation per topic.
    topic_anchor = (df.drop_duplicates("topic_id")
                      .set_index("topic_id")["label"]
                      .to_dict())

    return fig, term_to_topic, topic_anchor, bar_step


def build_export_jsonl(term: str, collocations: list[dict]) -> str:
    """Build the JSONL payload for the "Export" button.

    Walks every collocation entry matching ``term`` (across all
    topics), collects the underlying posts, dedupes by ``post_id``,
    and aggregates per-post metadata: which topics surfaced the
    post, which bigrams brought it in, and which PERSON / @-mention
    spans appear in it.

    The result is one JSON object per line. JSONL is the right shape
    for downstream ingest — ``pd.read_json(path, lines=True)`` reads
    it directly, and partial files stay parseable if a write is cut
    short.

    :param term: The clicked y-axis term (bare, no topic suffix).
    :param collocations: ``topic_collocations.json`` contents.
    :returns: A string of newline-separated JSON objects. Empty
              string if no collocations match (caller can still
              download it; an empty file is a valid signal that
              nothing matched).
    """
    matches = [c for c in collocations if c["term"] == term]
    if not matches:
        return ""

    # post_id -> aggregated record. Iteration order is preserved
    # so the JSONL comes out in a stable, reproducible order.
    agg: dict[str, dict] = {}
    for m in matches:
        topic_entry = {"topic_id": int(m["topic_id"]), "label": m["label"]}
        for coll in m["collocations"]:
            bigram = coll["bigram"]
            for p in coll.get("posts", []):
                pid = p["post_id"]
                if pid not in agg:
                    # Pull PERSON and mention texts from the spans.
                    # Stored as lists (not sets) for JSON-friendliness;
                    # de-duped while preserving first-appearance order.
                    persons: list[str] = []
                    mentions: list[str] = []
                    for s in p.get("person_spans", []):
                        kind = s.get("kind")
                        txt = s.get("text", "")
                        if kind == "person" and txt not in persons:
                            persons.append(txt)
                        elif kind == "mention" and txt not in mentions:
                            mentions.append(txt)
                    agg[pid] = {
                        "post_id": pid,
                        "account_id": p.get("account_id"),
                        "platform": p.get("platform"),
                        "term": term,
                        "topics": [],
                        "bigrams": [],
                        "persons": persons,
                        "mentions": mentions,
                        "text": p.get("text", ""),
                    }
                # Topics and bigrams are aggregated as we encounter
                # the post under each (topic, bigram) pair. Dedup by
                # value to handle the case where the same post is
                # listed under multiple bigrams of the same topic.
                if topic_entry not in agg[pid]["topics"]:
                    agg[pid]["topics"].append(topic_entry)
                if bigram not in agg[pid]["bigrams"]:
                    agg[pid]["bigrams"].append(bigram)

    return "\n".join(
        json.dumps(rec, ensure_ascii=False) for rec in agg.values()
    )


def render_collocations(term: str, collocations: list[dict]) -> html.Div:
    """Right-panel collocations block for ``term``.

    Two views per topic:

    * **By account** — collapsible per account, showing every bigram
      that account used and how often (per-account aggregates).
    * **Posts where bigram and topic co-occur** — collapsible per
      bigram, showing the actual post texts with PERSON / mention
      highlighting.
    """
    matches = [c for c in collocations if c["term"] == term]
    if not matches:
        return html.Div(html.I(f"No collocations recorded for '{term}'."))

    # Heading row: term title on the left, export button on the
    # right. The button id is a fixed string (not pattern-matched)
    # so the server callback can bind to it reliably even though
    # the button is rendered as output of another callback. There
    # is only one export button at a time, so a singleton id is fine.
    heading = html.Div(
        [
            html.H4(f"Collocations for '{term}'",
                    style={"margin": "0"}),
            html.Button(
                "⬇ Export posts (JSONL)",
                id="export-btn",
                n_clicks=0,
                style={
                    "padding": "4px 10px",
                    "background": "#e8f0fe",
                    "border": "1px solid #4285f4",
                    "borderRadius": "3px",
                    "cursor": "pointer",
                    "font": "inherit",
                    "fontWeight": "bold",
                    "color": "#1a73e8",
                },
            ),
        ],
        style={
            "display": "flex",
            "justifyContent": "space-between",
            "alignItems": "center",
            "marginBottom": "8px",
        },
    )

    sections: list = [heading]
    for m in matches:
        # The topic header is itself a clickable button. Clicking it
        # sends the user's view back to the left chart, scrolled so
        # this topic's facet row is visible. Identify the button by
        # topic_id, not term — under the faceted layout a term can
        # appear in multiple topics, so the term alone is ambiguous
        # and could scroll to the wrong facet.
        sections.append(html.Button(
            f"Topic {m['topic_id']}: {m['label']}  ↩ show on chart",
            id={"role": "topic-jump", "topic_id": int(m["topic_id"])},
            n_clicks=0,
            style={
                "display": "block",
                "margin": "8px 0 4px 0",
                "padding": "4px 8px",
                "background": "#f5f5f5",
                "border": "1px solid #ccc",
                "borderRadius": "3px",
                "cursor": "pointer",
                "font": "inherit",
                "fontWeight": "bold",
                "textAlign": "left",
            },
        ))

        # --- A. By-account aggregate ----------------------------------
        by_account: dict[str, list[tuple[str, int, float]]] = {}
        for entry in m["collocations"]:
            for acct, n in entry["by_account"].items():
                by_account.setdefault(acct, []).append(
                    (entry["bigram"], n, entry["pmi"])
                )
        if by_account:
            sections.append(html.B("By account"))
            for acct in sorted(by_account):
                rows = sorted(by_account[acct], key=lambda r: -r[1])
                sections.append(html.Details([
                    html.Summary(f"{acct}  ({len(rows)} bigrams)"),
                    html.Ul([
                        html.Li(f"{bg} — {n} post(s), PMI={pmi:.2f}")
                        for bg, n, pmi in rows
                    ]),
                ], open=False))

        # --- B. Co-located posts per bigram ---------------------------
        sections.append(html.B("Posts where bigram and topic co-occur"))
        for entry in m["collocations"]:
            posts = entry.get("posts", [])
            header = (
                f"\"{entry['bigram']}\" — {len(posts)} post(s), "
                f"PMI={entry['pmi']:.2f}"
            )
            if not posts:
                sections.append(html.Details([
                    html.Summary(header),
                    html.I("No post texts recorded."),
                ], open=False))
                continue
            sections.append(html.Details([
                html.Summary(header),
                html.Div([render_post_block(p) for p in posts]),
            ], open=False))
    return html.Div(sections)


def render_posts(term: str, term_posts: dict[str, list[dict]]) -> html.Div:
    """Bottom-panel block: every post containing ``term``, with
    PERSON / mention highlighting on each post's text."""
    posts = term_posts.get(term, [])
    if not posts:
        return html.Div(html.I(f"No posts found containing '{term}'."))
    return html.Div(
        [html.H4(f"Posts containing '{term}' ({len(posts)})")]
        + [render_post_block(p) for p in posts]
    )


# --- App assembly ----------------------------------------------------------

def build_app(artifacts: dict, max_topics: int | None = None) -> Dash:
    """Wire the figure, layout, and callback into a Dash app.

    :param max_topics: Optional cap on the number of topics shown on
                       the chart. The right panel still surfaces all
                       topics; this only affects chart density.
    """
    app = Dash(__name__)
    fig, term_to_topic, topic_anchor, bar_step = build_freq_figure(
        artifacts["frequencies"], max_topics=max_topics)

    # Small legend explaining the highlight colours.
    legend = html.Div([
        html.Span("PERSON", style={**PERSON_STYLE, "marginRight": "10px"}),
        html.Span("@mention", style=MENTION_STYLE),
    ], style={"fontSize": "0.85em", "marginBottom": "10px"})

    app.layout = html.Div([
        html.H2("Brand monitoring — topic & collocation explorer"),
        legend,
        # Store the topic -> anchor y_label mapping so the clientside
        # scroll callback can resolve a button click to a DOM target.
        # Keys must be strings to round-trip through JSON cleanly.
        dcc.Store(id="chart-meta", data={
            "topic_anchor": {str(k): v for k, v in topic_anchor.items()},
        }),
        # Selected term + download component, used by the export
        # button. selected-term is updated whenever a bar is clicked
        # so the export callback knows which term to package.
        dcc.Store(id="selected-term", data=None),
        dcc.Download(id="export-download"),
        html.Div([
            # Left: faceted chart in a fixed-height scrollable wrapper.
            # The faceted layout aligns each topic with its terms in
            # horizontal rows; the wrapper handles overflow so a tall
            # chart doesn't push the right panel off-screen.
            html.Div(
                id="freq-graph-wrapper",
                children=dcc.Graph(
                    id="freq-graph", figure=fig,
                    config={"displayModeBar": False},
                ),
                style={"flex": "1", "minWidth": "400px",
                       "height": "80vh", "overflowY": "scroll",
                       "border": "1px solid #eee"},
            ),
            # Right: stacked detail panels
            html.Div([
                html.Div(
                    id="colloc-panel",
                    children=html.I("Click a term on the left."),
                    style={"borderBottom": "1px solid #ccc",
                           "padding": "10px", "overflow": "auto",
                           "maxHeight": "60vh"},
                ),
                html.Div(
                    id="posts-panel",
                    children="",
                    style={"padding": "10px", "overflow": "auto",
                           "maxHeight": "35vh"},
                ),
            ], style={"flex": "1", "minWidth": "400px",
                      "borderLeft": "1px solid #ccc"}),
        ], style={"display": "flex", "gap": "10px"}),
    ])

    # Term-to-topic map exposed to the click callback below: bar
    # y-values now look like "term · topic label", and we want to
    # send just the bare term to the right panel.
    term_to_topic_local = term_to_topic

    @app.callback(
        Output("colloc-panel", "children"),
        Output("posts-panel", "children"),
        Output("selected-term", "data"),
        Input("freq-graph", "clickData"),
    )
    def on_click(click_data):
        if not click_data:
            return html.I("Click a term on the left."), "", None
        # The y label on the new chart is "term  ·  topic label";
        # strip the topic suffix to recover the bare term so the
        # downstream lookups (collocations, term_posts) still work.
        y_label = click_data["points"][0]["y"]
        term = y_label.split("  ·  ", 1)[0]
        return (
            render_collocations(term, artifacts["collocations"]),
            render_posts(term, artifacts["term_posts"]),
            term,
        )

    @app.callback(
        Output("export-download", "data"),
        Input("export-btn", "n_clicks"),
        State("selected-term", "data"),
        prevent_initial_call=True,
    )
    def on_export(n_clicks, term):
        """Build and serve the JSONL export when the user clicks
        the Export button.

        prevent_initial_call=True prevents the callback firing at
        page load (when the button doesn't yet exist anyway — it's
        produced by render_collocations on first term click). The
        button's n_clicks is the trigger; selected-term is the
        payload key, read as State so it doesn't itself trigger.

        :returns: A dict ready for dcc.Download, or no_update if
                  there's nothing meaningful to export (e.g. the
                  callback fired before a term was selected).
        """
        if not n_clicks or not term:
            from dash import no_update
            return no_update
        payload = build_export_jsonl(term, artifacts["collocations"])
        # Filename: term with spaces->underscores so the OS doesn't
        # complain. Append .jsonl to make the format obvious in any
        # downstream tool.
        safe_term = term.replace(" ", "_").replace("/", "_")
        filename = f"export_{safe_term}.jsonl"
        return dcc.send_string(payload, filename=filename)

    # Clientside scroll-to-topic callback. Find the y-tick whose
    # text matches the topic's anchor y_label ("term  ·  topic
    # label" for the topic's top term) and scroll the wrapper so
    # it's centred. The y_label is globally unique even when a
    # term appears in multiple topics, so a textContent match is
    # unambiguous. Annotations are hidden in the rendered DOM, so
    # we anchor on ticks instead.
    app.clientside_callback(
        """
        function(n_clicks_list, ids, meta) {
            console.log("topic-jump callback fired",
                        {n_clicks_list, ids, meta});
            if (!ids || ids.length === 0) {
                console.warn("bail A: no ids in callback input");
                return window.dash_clientside.no_update;
            }
            let max_clicks = 0, target_topic = null;
            for (let i = 0; i < ids.length; i++) {
                if (n_clicks_list[i] && n_clicks_list[i] > max_clicks) {
                    max_clicks = n_clicks_list[i];
                    target_topic = ids[i].topic_id;
                }
            }
            console.log("resolved target_topic =", target_topic);
            if (target_topic === null) {
                console.warn("bail B: target_topic is null (n_clicks all 0?)");
                return window.dash_clientside.no_update;
            }

            const wrapper = document.getElementById("freq-graph-wrapper");
            console.log("wrapper element =", wrapper);
            if (!wrapper) {
                console.warn("bail C: freq-graph-wrapper not found");
                return window.dash_clientside.no_update;
            }

            const anchors = (meta && meta.topic_anchor) || {};
            const target_label = anchors[String(target_topic)];
            console.log("target_label =", target_label,
                        " (from anchors:", anchors, ")");
            if (!target_label) {
                console.warn("bail D: no anchor for topic", target_topic);
                return window.dash_clientside.no_update;
            }

            // Plotly renders facet annotations as <text> elements
            // inside <g class="annotation"> (or under
            // .infolayer.annotation-text-g depending on plotly
            // version). Each topic has exactly one annotation, so
            // matching by textContent is unambiguous — unlike
            // y-ticks, which can repeat across facets when a term
            // belongs to multiple topics.
            const annotations = wrapper.querySelectorAll(
                "g.annotation text, g.annotation-text-g text"
            );
            console.log("found", annotations.length, "annotation elements");
            let target_el = null;
            for (const t of annotations) {
                if (t.textContent === target_label) {
                    target_el = t;
                    break;
                }
            }
            console.log("target_el =", target_el);
            if (!target_el) {
                const ann_texts = Array.from(annotations).map(t => t.textContent);
                console.warn("bail E: no annotation matched", target_label,
                             "available:", ann_texts);
                return window.dash_clientside.no_update;
            }

            const wrap_rect = wrapper.getBoundingClientRect();
            const tgt_rect = target_el.getBoundingClientRect();
            const offset_in_wrapper =
                tgt_rect.top - wrap_rect.top + wrapper.scrollTop;
            console.log("scrolling wrapper to offset", offset_in_wrapper);
            wrapper.scrollTo({
                top: Math.max(0, offset_in_wrapper - wrapper.clientHeight / 2),
                behavior: "smooth",
            });
            return String(target_topic);
        }
        """,
        Output("freq-graph-wrapper", "data-last-jump"),
        Input({"role": "topic-jump", "topic_id": ALL}, "n_clicks"),
        State({"role": "topic-jump", "topic_id": ALL}, "id"),
        State("chart-meta", "data"),
    )

    return app


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--indir", type=Path, default=Path("data/02-enrich"))
    p.add_argument("--port", type=int, default=8050)
    p.add_argument("--debug", action="store_true")
    p.add_argument(
        "--max-topics", type=int, default=None,
        help="Show only the top-N topics on the chart (default: all). "
             "Useful when BERTopic produced many small topics — the "
             "chart can become hard to read with >30-ish facets.",
    )
    args = p.parse_args()
    artifacts = load_artifacts(args.indir)
    app = build_app(artifacts, max_topics=args.max_topics)
    app.run(debug=args.debug, port=args.port)


if __name__ == "__main__":
    main()
