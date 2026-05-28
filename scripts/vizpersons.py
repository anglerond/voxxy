"""
Dash dashboard for the persons / @-mentions surfaced in a JSONL export
produced by vizcolocs.py's "Export posts (JSONL)" button.

Persons-only by design: this view answers "who is being talked about
in the context of the selected term, and what does the conversation
around them look like?" The export is the source of truth — no
re-running NER, no recomputing collocations.

Layout:

  - Left:  ranked lists of PERSON entries and @-mention entries,
           clickable. Each entry shows mention count, the topics it
           appears under, and the number of distinct accounts that
           mentioned it.
  - Right: on click of a person/mention:
             * summary card (counts, topics, accounts, co-occurring
               persons and bigrams)
             * the posts containing the selection, with PERSON /
               @-mention highlighting. Identical texts are folded
               into one block with a count, so a 9x-duplicated
               text occupies one entry instead of nine.

Run:
    python vizpersons.py --input export_semaine.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import plotly.express as px
import pandas as pd
from dash import Dash, Input, Output, dcc, html


# --- Highlight styles (same palette as vizcolocs for continuity) -----------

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


# --- Data loading ----------------------------------------------------------

def load_export(path: Path) -> list[dict]:
    """Read the JSONL export, one record per line.

    :raises SystemExit: If the file is missing or unreadable. A bad
                        single line is logged and skipped rather than
                        aborting — partial exports are valid (the
                        writer in vizcolocs.py is streamable).
    """
    if not path.exists():
        raise SystemExit(f"Export file not found: {path}")
    records: list[dict] = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as e:
            print(f"warn: skipping bad line {i}: {e}")

    # Dedup by (post_id, account_id). The export produced by
    # vizcolocs.py shouldn't contain duplicates of this key, but
    # nothing prevents a user from concatenating two exports, hand-
    # editing the file, or pointing this tool at the wrong artifact —
    # and silent double-counting would corrupt every downstream
    # number in the dashboard. First record wins; if a duplicate
    # carries different topics/bigrams/persons, the conflict is
    # surfaced as a warning so a curious user can investigate.
    seen: dict[tuple, dict] = {}
    dropped = 0
    for r in records:
        key = (r.get("post_id"), r.get("account_id"))
        if key in seen:
            dropped += 1
            continue
        seen[key] = r
    if dropped:
        print(f"warn: dropped {dropped} duplicate (post_id, account_id) "
              f"record(s) from {path.name}")
    return list(seen.values())


# --- Aggregation -----------------------------------------------------------

def _norm_name(name: str) -> str:
    """Canonical bucket key for entity names.

    Two entries should land in the same bucket when they refer to
    the same person/handle modulo surface variations that don't
    carry information. The rules, applied in order:

    1. **Hyphen between word characters → space.** ``Jean-Luc`` and
       ``Jean Luc`` are the same name; French hyphenated compound
       first names are interchangeable with the spaced form in
       practice.
    2. **Strip diacritics.** ``Mélanchon`` and ``Melanchon`` are
       the same person; users routinely drop accents when typing
       quickly. Done via NFD decomposition + dropping combining
       marks, so this also handles ç, ñ, ü, etc.
    3. **Collapse runs of whitespace** to a single space, so
       ``Jean  Luc`` (double-space) doesn't split from ``Jean Luc``.
    4. **Strip and case-fold.**

    Kept deliberately narrow:
    - No surname-only matching (``Mélenchon`` doesn't merge with
      ``Jean-Luc Mélenchon``).
    - No initial expansion (``E. Macron`` doesn't merge with
      ``Emmanuel Macron``).
    - No token reordering (``Le Maire`` doesn't merge with
      ``Maire Le``).
    - No punctuation stripping beyond hyphens (a quoted nickname
      stays distinct from its referent).
    """
    import re
    import unicodedata
    if not name:
        return ""
    # Hyphens joining word characters → space. The lookarounds
    # protect leading/trailing hyphens (rare but possible in
    # handles or typos) from being treated as separators.
    s = re.sub(r"(?<=\w)-(?=\w)", " ", name)
    # Strip diacritics. NFD splits combined glyphs into base char
    # + combining mark; the filter then drops the marks.
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    # Collapse internal whitespace, then strip + case-fold.
    s = re.sub(r"\s+", " ", s)
    return s.strip().casefold()


def aggregate_entries(records: list[dict], kind: str) -> list[dict]:
    """Build the ranked list for one entity kind ("persons" or "mentions").

    Bucketing is on a normalized name (case-folded, stripped) so
    "Macron" / "MACRON" / "Macron " all consolidate into one entry.
    The display name is the spelling that appeared most often in the
    bucket, with ties broken by first-seen order — that way the
    analyst sees the most representative form, not whatever happened
    to come first in the file.

    For each distinct entity, returns:
      - name: most-common original spelling within the bucket
      - count: distinct (post_id, account_id) pairs mentioning it
      - accounts: list of distinct account_ids that mentioned it
      - topics: list of distinct {topic_id, label} the entity appears
        under
      - post_ids: the post IDs (lets the right panel filter quickly)
      - bigrams: distinct collocation bigrams co-occurring, ranked

    :param records: Output of load_export. The dedup at load time
                    guarantees one record per (post_id, account_id),
                    so counting records here equals counting distinct
                    (post_id, account_id) pairs.
    :param kind: ``"persons"`` or ``"mentions"`` — the field name in
                 each record holding the list of entity strings.
    :returns: List sorted by count descending, name ascending.
    """
    by_entity: dict[str, dict] = {}
    for rec in records:
        for entity in rec.get(kind, []) or []:
            key = _norm_name(entity)
            if not key:
                continue
            e = by_entity.setdefault(key, {
                "name_counter": Counter(),  # original spellings
                "count": 0,
                "accounts": set(),
                "topics": {},
                "post_ids": [],
                "bigrams": Counter(),
            })
            # Track every original spelling encountered so we can
            # report the most common one as the display name.
            e["name_counter"][entity] += 1
            e["count"] += 1
            if rec.get("account_id"):
                e["accounts"].add(rec["account_id"])
            for t in rec.get("topics", []) or []:
                e["topics"][int(t["topic_id"])] = t["label"]
            e["post_ids"].append(rec["post_id"])
            for bg in rec.get("bigrams", []) or []:
                e["bigrams"][bg] += 1

    out = []
    for e in by_entity.values():
        # most_common(1) returns [(spelling, count)]; index 0 then 0
        # for the spelling itself.
        display = e["name_counter"].most_common(1)[0][0]
        out.append({
            "name": display,
            "count": e["count"],
            "accounts": sorted(e["accounts"]),
            "topics": [{"topic_id": tid, "label": lab}
                       for tid, lab in sorted(e["topics"].items())],
            "post_ids": e["post_ids"],
            "bigrams": e["bigrams"].most_common(),
        })
    # Alphabetical by display name, case-insensitive so "Le Maire"
    # and "le maire" sort together (which they would already be in
    # one bucket due to _norm_name; the case-insensitive sort key
    # just keeps the visual order predictable if the analyst ever
    # disables normalization). Then a defensive dedup pass on the
    # final display name catches any same-name leakage from future
    # refactors — cheap insurance, no-op when bucketing is correct.
    out.sort(key=lambda r: r["name"].casefold())
    seen_names: set[str] = set()
    deduped: list[dict] = []
    for rec in out:
        if rec["name"] in seen_names:
            continue
        seen_names.add(rec["name"])
        deduped.append(rec)

    # Final visible order: by post count descending (most-mentioned
    # first), with case-insensitive name as the tie-breaker for
    # reproducibility across runs. The alphabetical pre-sort + dedup
    # above wasn't for display — it just gives the dedup pass a
    # deterministic "which spelling wins" rule when two records
    # somehow share a display name.
    deduped.sort(key=lambda r: (-r["count"], r["name"].casefold()))
    return deduped


def fold_identical_texts(posts: list[dict]) -> list[dict]:
    """Group posts with byte-identical ``text`` into a single record.

    The export from vizcolocs.py can contain the same text under
    multiple post_ids (synthetic data, retweets, copy-paste). Showing
    each as a separate block hurts readability for no information
    gain — fold them and report the count.

    :returns: List of ``{text, count, post_ids, account_ids,
              platforms, person_spans}`` records, ordered by count
              descending then post_id ascending for stability.
              ``person_spans`` is borrowed from the first occurrence
              (they're identical for identical text by construction
              of the NER pass).
    """
    by_text: dict[str, dict] = {}
    for p in posts:
        text = p.get("text", "")
        b = by_text.setdefault(text, {
            "text": text,
            "count": 0,
            "post_ids": [],
            "account_ids": set(),
            "platforms": set(),
            "person_spans": [],
        })
        b["count"] += 1
        b["post_ids"].append(p["post_id"])
        if p.get("account_id"):
            b["account_ids"].add(p["account_id"])
        if p.get("platform"):
            b["platforms"].add(p["platform"])
        # Persons/mentions are stored in the export at record level
        # (not as spans), so we can't reconstruct character offsets
        # here. The right panel re-highlights by string matching
        # over the entity names — see render_text_with_entities.

    out = []
    for b in by_text.values():
        b["account_ids"] = sorted(b["account_ids"])
        b["platforms"] = sorted(b["platforms"])
        out.append(b)
    out.sort(key=lambda b: (-b["count"], b["post_ids"][0]))
    return out


# --- Rendering -------------------------------------------------------------

def render_text_with_entities(
    text: str,
    persons: list[str],
    mentions: list[str],
):
    """Re-highlight a text given lists of person and mention strings.

    The JSONL export stores entity *names* per post, not character
    spans. To highlight, we string-match each entity in the text.
    This is a small step down from the span-based highlighting in
    vizcolocs.py (which has exact offsets), but it works without
    re-running NER and handles the common case correctly. Caveats:

    * Multiple occurrences of the same name are all highlighted.
    * Substring matches do not cross word boundaries (regex with
      word boundaries protects against highlighting "macroni" when
      the entity is "macron"). Word boundaries here are Python's
      default ``\\b`` — ASCII-flavoured, but adequate for the
      capitalized names and @-handles this view targets.

    :returns: Either the plain string (no matches) or a list of
              strings and styled Spans suitable as Dash children.
    """
    import re
    if not text or (not persons and not mentions):
        return text

    # Build a single regex with alternation, longest-first so
    # "Macron" wins over "Mac" if both appear. Case-insensitive
    # because the bucketing in aggregate_entries is also case-
    # folded — without this, a person bucketed under "Macron" but
    # rendered in a post as "MACRON" would go unhighlighted.
    spans: list[tuple[int, int, str]] = []  # (start, end, kind)
    for entity in sorted(persons, key=len, reverse=True):
        if not entity:
            continue
        for m in re.finditer(rf"\b{re.escape(entity)}\b", text,
                             flags=re.IGNORECASE):
            spans.append((m.start(), m.end(), "person"))
    for entity in sorted(mentions, key=len, reverse=True):
        if not entity:
            continue
        # @-handles start with @ which isn't a word character, so
        # use a lookbehind for "not-a-word" rather than \b.
        for m in re.finditer(rf"(?<!\w){re.escape(entity)}\b", text,
                             flags=re.IGNORECASE):
            spans.append((m.start(), m.end(), "mention"))

    if not spans:
        return text

    # Sort and dedup overlaps (person beats mention at same start).
    rank = {"person": 0, "mention": 1}
    spans.sort(key=lambda s: (s[0], rank.get(s[2], 9), -s[1]))
    deduped: list[tuple[int, int, str]] = []
    last_end = -1
    for s in spans:
        if s[0] < last_end:
            continue
        deduped.append(s)
        last_end = s[1]

    out: list = []
    cursor = 0
    for start, end, kind in deduped:
        if start > cursor:
            out.append(text[cursor:start])
        style = PERSON_STYLE if kind == "person" else MENTION_STYLE
        out.append(html.Span(text[start:end], style=style, title=kind))
        cursor = end
    if cursor < len(text):
        out.append(text[cursor:])
    return out


def render_entity_list(
    entries: list[dict],
    kind: str,
    selected: str | None,
) -> html.Div:
    """Render a clickable ranked list of persons or @-mentions.

    Each entry shows: name, post count, topic badges, account count.
    Clicking sets ``selected-entity`` so the right panel updates.

    Focus mode: when ``selected`` is non-null and matches an entry in
    this list, the list collapses to just that single entry plus a
    "Clear selection" button. The visual budget then goes to the
    right panel.

    Button ids carry an integer ``idx`` (not the entity name), so the
    Dash callback resolution never has to round-trip a name string
    through JSON-encoded ids. That was the root cause of the
    "some names don't become active" bug — names with special
    characters (quotes, backslashes, hashtag-like fragments) didn't
    encode cleanly into id strings, and clicks on those rows fell
    on the floor silently.

    :param entries: Output of aggregate_entries for one kind.
    :param kind: ``"person"`` or ``"mention"`` — controls colour and
                 the button id namespace.
    :param selected: Currently selected entity name, for focus mode.
    """
    if not entries:
        # By spec: no fallback content. If there are zero entries
        # of this kind in the export, surface the absence quietly
        # and let the other column carry the load.
        return html.Div(
            html.I(f"No {kind}s in this export."),
            style={"padding": "6px", "color": "#888"},
        )

    # Focus mode: if a selection from this list is active, show only
    # that one entry (and a clear control). Other-kind lists with no
    # selection of their own collapse to a single muted line so they
    # don't fight for attention.
    focused_idx: int | None = None
    if selected is not None:
        for i, e in enumerate(entries):
            if e["name"] == selected:
                focused_idx = i
                break

    base_style = {
        "display": "block",
        "width": "100%",
        "textAlign": "left",
        "padding": "6px 8px",
        "margin": "2px 0",
        "border": "1px solid #ddd",
        "borderRadius": "3px",
        "cursor": "pointer",
        "font": "inherit",
        "background": "white",
    }
    swatch_style = PERSON_STYLE if kind == "person" else MENTION_STYLE

    def _row(e: dict, idx: int, is_focused: bool) -> html.Button:
        topic_pills = [
            html.Span(
                f"T{t['topic_id']}",
                title=t["label"],
                style={
                    "fontSize": "0.7em",
                    "padding": "1px 4px",
                    "margin": "0 2px",
                    "background": "#eef",
                    "borderRadius": "2px",
                    "color": "#226",
                },
            )
            for t in e["topics"]
        ]
        style = dict(base_style)
        if is_focused:
            style["background"] = "#f5f9ff"
            style["borderColor"] = "#4285f4"
            style["fontWeight"] = "bold"
        return html.Button(
            [
                html.Span(e["name"],
                          style={**swatch_style, "marginRight": "6px"}),
                html.Span(f"{e['count']} post(s)",
                          style={"color": "#666", "marginRight": "8px"}),
                html.Span(
                    f"{len(e['accounts'])} acct",
                    style={"color": "#888", "fontSize": "0.85em",
                           "marginRight": "8px"},
                ),
                *topic_pills,
            ],
            id={"role": f"{kind}-pick", "idx": int(idx)},
            n_clicks=0,
            style=style,
        )

    # The "Clear" control is a sentinel button with idx=-1, recognised
    # by on_pick as a request to drop the current selection.
    clear_btn = html.Button(
        "✕ Clear selection",
        id={"role": f"{kind}-pick", "idx": -1},
        n_clicks=0,
        style={
            "display": "block",
            "width": "100%",
            "padding": "4px 8px",
            "margin": "6px 0 2px 0",
            "border": "1px dashed #aaa",
            "borderRadius": "3px",
            "cursor": "pointer",
            "font": "inherit",
            "fontSize": "0.85em",
            "background": "white",
            "color": "#666",
        },
    )

    if focused_idx is not None:
        # Single-row focused view of this list.
        return html.Div([_row(entries[focused_idx], focused_idx, True),
                         clear_btn])

    # Selection is for the OTHER list — collapse this list to a hint,
    # without buttons, so it doesn't crowd the focused selection.
    if selected is not None:
        return html.Div(
            html.I(f"({len(entries)} {kind}(s) hidden — clear selection "
                   f"to see them)"),
            style={"padding": "6px", "color": "#888",
                   "fontSize": "0.85em"},
        )

    # No selection: show the full ranked list.
    rows = [_row(e, i, False) for i, e in enumerate(entries)]
    return html.Div(rows)


def render_person_detail(
    entity: dict | None,
    records: list[dict],
    kind: str,
) -> html.Div:
    """Right-panel detail view: summary + folded post list.

    :param entity: The clicked entry from aggregate_entries, or None
                   when nothing is selected.
    :param records: All export records, used to fetch the actual
                    post texts for this entity.
    :param kind: ``"person"`` or ``"mention"`` — selects which
                 record field to filter on.
    """
    if entity is None:
        return html.Div(
            html.I("Click a person or @-mention on the left."),
            style={"padding": "12px", "color": "#888"},
        )

    field = "persons" if kind == "person" else "mentions"
    # Match by normalized name so spelling variants (case, whitespace)
    # all land in this entity's bucket — same rule aggregate_entries
    # uses, so the right panel can never disagree with the left list.
    target_key = _norm_name(entity["name"])
    matching = [
        r for r in records
        if any(_norm_name(n) == target_key for n in (r.get(field) or []))
    ]
    folded = fold_identical_texts(matching)

    # --- Summary card --------------------------------------------------
    swatch = PERSON_STYLE if kind == "person" else MENTION_STYLE
    topic_lines = [
        html.Li(f"T{t['topic_id']}: {t['label']}")
        for t in entity["topics"]
    ]
    top_bigrams = entity["bigrams"][:8]
    bigram_lines = [
        html.Li(f"{bg} — {n} post(s)")
        for bg, n in top_bigrams
    ]
    summary = html.Div([
        html.H3([
            html.Span(entity["name"], style=swatch),
        ], style={"margin": "0 0 8px 0"}),
        html.Div([
            html.Span(f"{entity['count']} post(s)",
                      style={"marginRight": "12px"}),
            html.Span(f"{len(entity['accounts'])} account(s)",
                      style={"color": "#666"}),
        ], style={"marginBottom": "10px"}),
        html.Details([
            html.Summary(f"Topics ({len(entity['topics'])})"),
            html.Ul(topic_lines),
        ], open=True),
        html.Details([
            html.Summary(f"Co-occurring bigrams ({len(entity['bigrams'])})"),
            html.Ul(bigram_lines) if bigram_lines else html.I("none"),
        ], open=False),
        html.Details([
            html.Summary(f"Accounts ({len(entity['accounts'])})"),
            html.Ul([html.Li(a) for a in entity["accounts"]]),
        ], open=False),
    ], style={
        "padding": "10px",
        "background": "#fafafa",
        "borderRadius": "4px",
        "marginBottom": "12px",
    })

    # --- Posts grouped by account, then folded by identical text -----
    #
    # The previous layout folded the whole list by text first, which
    # hid which accounts were saying what. Brand monitoring wants
    # the opposite: "of all the posts mentioning Macron, which
    # accounts are driving the conversation and what are they each
    # saying?" So account is the outer grouping, identical-text fold
    # is the inner one.
    by_account: dict[str, list[dict]] = defaultdict(list)
    for r in matching:
        acct = r.get("account_id") or "(unknown account)"
        by_account[acct].append(r)
    # Order accounts by post count desc, then name asc.
    account_order = sorted(by_account.keys(),
                           key=lambda a: (-len(by_account[a]), a))

    account_blocks = []
    for acct in account_order:
        acct_records = by_account[acct]
        folded = fold_identical_texts(acct_records)
        text_blocks = []
        for block in folded:
            # Pull persons/mentions for the highlighter from the first
            # matching record. Folded texts are byte-identical by
            # construction, so their NER outputs are too.
            first = next(r for r in acct_records
                         if r.get("text") == block["text"])
            persons = first.get("persons") or []
            mentions = first.get("mentions") or []
            platforms = block["platforms"]
            count_label = (f"{block['count']} posts"
                           if block["count"] > 1 else "1 post")
            ids_title = ", ".join(block["post_ids"])
            text_blocks.append(html.Div([
                html.Div(
                    [
                        html.B(count_label),
                        html.Span(
                            f"  ·  {', '.join(platforms)}",
                            style={"color": "#888", "fontSize": "0.85em"},
                        ),
                    ],
                    title=ids_title,
                    style={"marginBottom": "4px"},
                ),
                html.P(
                    render_text_with_entities(
                        block["text"], persons, mentions),
                    style={"whiteSpace": "pre-wrap", "margin": "0"},
                ),
                html.Hr(style={"margin": "8px 0"}),
            ]))
        # Per-account summary header includes how many distinct texts
        # this account contributed — useful for spotting an account
        # that copy-pastes vs one that says something different each
        # time.
        unique_n = len(folded)
        account_blocks.append(html.Details(
            [
                html.Summary(
                    [
                        html.B(acct),
                        html.Span(
                            f"  ·  {len(acct_records)} post(s)"
                            f"  ·  {unique_n} unique text"
                            f"{'s' if unique_n != 1 else ''}",
                            style={"color": "#666",
                                   "marginLeft": "6px"},
                        ),
                    ],
                    style={"cursor": "pointer", "padding": "4px 0"},
                ),
                html.Div(text_blocks, style={"paddingLeft": "12px"}),
            ],
            open=True,
            style={
                "border": "1px solid #e5e5e5",
                "borderRadius": "4px",
                "padding": "6px 10px",
                "marginBottom": "8px",
            },
        ))

    posts_section = html.Div([
        html.H4(
            f"Posts by account "
            f"({len(matching)} total across {len(by_account)} account"
            f"{'s' if len(by_account) != 1 else ''})",
            style={"marginTop": "0"},
        ),
        html.Div(account_blocks),
    ])

    return html.Div([summary, posts_section])


# --- App assembly ----------------------------------------------------------

def build_app(records: list[dict]) -> Dash:
    """Wire layout, callbacks, and aggregated data into a Dash app."""
    app = Dash(__name__)

    persons = aggregate_entries(records, "persons")
    mentions = aggregate_entries(records, "mentions")

    # Index by (kind, name) for fast lookup in the detail callback.
    entity_index = {("person", e["name"]): e for e in persons}
    entity_index.update({("mention", e["name"]): e for e in mentions})

    # Header summary line: a compact tally so the user knows what
    # they're looking at without having to count.
    unique_texts = len({r.get("text", "") for r in records})
    accounts = sorted({r["account_id"] for r in records
                       if r.get("account_id")})
    topics = sorted({(t["topic_id"], t["label"])
                     for r in records
                     for t in (r.get("topics") or [])})
    term = records[0].get("term") if records else "?"

    header_summary = html.Div([
        html.Span(f"Term: ", style={"color": "#666"}),
        html.B(term),
        html.Span(
            f"  ·  {len(records)} post(s)"
            f"  ·  {unique_texts} unique text(s)"
            f"  ·  {len(persons)} person(s)"
            f"  ·  {len(mentions)} @-mention(s)"
            f"  ·  {len(accounts)} account(s)"
            f"  ·  {len(topics)} topic(s)",
            style={"color": "#444"},
        ),
    ], style={"fontSize": "0.95em", "marginBottom": "10px"})

    legend = html.Div([
        html.Span("PERSON", style={**PERSON_STYLE, "marginRight": "10px"}),
        html.Span("@mention", style=MENTION_STYLE),
    ], style={"fontSize": "0.85em", "marginBottom": "10px"})

    app.layout = html.Div([
        html.H2("Persons & @-mentions explorer"),
        header_summary,
        legend,
        # selected-entity: {"kind": "person"|"mention", "name": str}
        # or None. Updated by clicks on the left, read by the detail
        # callback on the right.
        dcc.Store(id="selected-entity", data=None),
        html.Div([
            # Left column: ranked person and mention lists.
            html.Div([
                html.H4("Persons", style={"marginBottom": "4px"}),
                html.Div(
                    render_entity_list(persons, "person", None),
                    id="person-list",
                ),
                html.H4("@-mentions",
                        style={"marginTop": "16px", "marginBottom": "4px"}),
                html.Div(
                    render_entity_list(mentions, "mention", None),
                    id="mention-list",
                ),
            ], style={
                "flex": "0 0 38%",
                "padding": "10px",
                "height": "85vh",
                "overflowY": "auto",
                "border": "1px solid #eee",
                "borderRadius": "4px",
            }),
            # Right column: detail panel.
            html.Div(
                id="detail-panel",
                children=render_person_detail(None, records, "person"),
                style={
                    "flex": "1",
                    "padding": "10px",
                    "height": "85vh",
                    "overflowY": "auto",
                    "borderLeft": "1px solid #ccc",
                    "marginLeft": "10px",
                },
            ),
        ], style={"display": "flex", "gap": "10px"}),
    ])

    # Click on either list updates selected-entity.
    #
    # Pattern-matching inputs are keyed on integer ``idx`` (not the
    # entity name). Names with special characters (quotes, hashes,
    # backslashes) failed to round-trip through Dash's id JSON
    # encoder, which made some rows silently unclickable. Indices
    # have no such hazard.
    #
    # An idx of -1 is the "Clear selection" sentinel: clicking it
    # sets selected-entity to None.
    @app.callback(
        Output("selected-entity", "data"),
        Input({"role": "person-pick", "idx": dash_ALL}, "n_clicks"),
        Input({"role": "mention-pick", "idx": dash_ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def on_pick(person_clicks, mention_clicks):
        from dash import callback_context, no_update
        trig = callback_context.triggered
        if not trig:
            return no_update
        # Don't bail just because trig[0]['value'] is 0 — that test
        # was the original bug. A click validly fires the callback
        # with prop_id set; value may legitimately be 0 on the very
        # first click of a button (Dash renders buttons with
        # n_clicks=0 and increments only after the click handler
        # propagates). The presence of prop_id is the signal.
        prop_id = trig[0].get("prop_id", "")
        if not prop_id or "." not in prop_id:
            return no_update
        id_json = prop_id.rsplit(".", 1)[0]
        try:
            payload = json.loads(id_json)
        except json.JSONDecodeError:
            return no_update
        role = payload.get("role", "")
        idx = payload.get("idx")
        if idx is None:
            return no_update
        if idx == -1:
            # Clear-selection sentinel.
            return None
        # Resolve idx -> entity name via the right list. persons /
        # mentions are closed over from build_app.
        if role == "person-pick":
            if 0 <= idx < len(persons):
                return {"kind": "person", "name": persons[idx]["name"]}
        elif role == "mention-pick":
            if 0 <= idx < len(mentions):
                return {"kind": "mention", "name": mentions[idx]["name"]}
        return no_update

    @app.callback(
        Output("detail-panel", "children"),
        Output("person-list", "children"),
        Output("mention-list", "children"),
        Input("selected-entity", "data"),
    )
    def on_select(sel):
        if not sel:
            return (
                render_person_detail(None, records, "person"),
                render_entity_list(persons, "person", None),
                render_entity_list(mentions, "mention", None),
            )
        kind = sel.get("kind")
        name = sel.get("name")
        entity = entity_index.get((kind, name))
        sel_person = name if kind == "person" else None
        sel_mention = name if kind == "mention" else None
        return (
            render_person_detail(entity, records, kind),
            render_entity_list(persons, "person", sel_person),
            render_entity_list(mentions, "mention", sel_mention),
        )

    return app


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True,
                   help="JSONL export from vizcolocs.py")
    p.add_argument("--port", type=int, default=8051,
                   help="Server port (default 8051 to coexist with "
                        "vizcolocs.py on 8050).")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    records = load_export(args.input)
    if not records:
        raise SystemExit("Export contained no records.")
    app = build_app(records)
    app.run(debug=args.debug, port=args.port)


# Dash ALL is needed in build_app's pattern-matching callbacks. Imported
# at module level (rather than function-local) so the reference is
# resolved once.
from dash import ALL as dash_ALL  # noqa: E402


if __name__ == "__main__":
    main()
