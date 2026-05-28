"""
Named-entity recognition for stage-1 enrichment.

Runs CamemBERT-NER over post texts and returns character-offset spans
for every PERSON mention, plus @-mention spans matched by regex.

The HuggingFace stack is loaded lazily inside ``extract_person_spans``
so importing this module is cheap and safe to do unconditionally from
topics.py (no implicit network access, no HF env requirement at import
time). The expensive load happens once on the first call.

Graceful degradation: if spaCy/transformers isn't importable, the model
can't be downloaded, or any other failure occurs, the functions emit
empty person_spans lists and log a warning. NER is an enrichment, not
a core deliverable.
"""
from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, cast, Any

if TYPE_CHECKING:
    from transformers import Pipeline


# @-mention regex. Matches @ followed by 2+ word chars (letters, digits,
# underscore). Conservative: won't match standalone "@" or single-char
# handles. Compatible with both Instagram and TikTok handle rules.
MENTION_RE = re.compile(r"@\w{2,}")


def _load_pipeline(model_name: str) -> "Pipeline | None":
    """Load the HuggingFace NER pipeline, or return ``None`` on failure.

    Failures handled: ``transformers`` not installed, model files
    missing from the HF cache when ``HF_HUB_OFFLINE=1``, network errors,
    out-of-memory, anything else raised during pipeline construction.

    :param model_name: HF model id, e.g. ``"Jean-Baptiste/camembert-ner"``.
    :returns: A ready-to-call ``pipeline`` instance, or ``None`` if the
              load failed (caller should treat that as "NER disabled").
    """
    # Import locally so callers that never enable NER pay no
    # transformers/torch import cost. Critically, this also keeps
    # `from ner import ...` cheap and safe — topics.py imports this
    # module at startup, long before --ner is consulted.
    try:
        from transformers import pipeline
    except ImportError as e:
        logging.warning(
            "NER disabled: transformers not importable (%s). "
            "Install with: pip install transformers torch", e)
        return None

    try:
        # Use keyword for task and cast to the Pipeline typing to satisfy
        # static type checkers which have narrow Literal overloads for
        # pipeline(). At runtime this just returns the HF pipeline object.
        # Call via an Any-cast to avoid overly-restrictive typing stubs for
        # transformers.pipeline (which can reject valid task literals).
        p = cast(Any, pipeline)(
            task="ner",
            model=model_name,
            aggregation_strategy="simple",
        )
        return cast("Pipeline", p)
    except Exception as e:  # noqa: BLE001 — graceful degradation
        logging.warning(
            "NER disabled: failed to load %r (%s). "
            "Try --ner-model with a different id, or pre-download with "
            "the existing --download-only/--cache-dir flags.",
            model_name, e)
        return None


def _ner_spans(text: str, ner_pipe: "Pipeline") -> list[dict]:
    """Run the NER pipeline over one post and extract PERSON spans.

    Uses ``aggregation_strategy="simple"`` so multi-token names come
    back as single entities with character-level ``start``/``end``
    offsets that index directly into ``text``.

    :returns: List of ``{start, end, text, kind: "person"}`` for every
              PERSON entity. Empty list on empty input or pipeline
              error.
    """
    if not text:
        return []
    try:
        ents = ner_pipe(text)
    except Exception as e:  # noqa: BLE001
        logging.debug("NER call failed on a post: %s", e)
        return []
    spans = []
    for ent in ents:
        # CamemBERT-NER uses "PER" for persons. Some models use
        # "PERSON" — accept both so swapping --ner-model stays simple.
        if ent.get("entity_group") not in ("PER", "PERSON"):
            continue
        spans.append({
            "start": int(ent["start"]),
            "end": int(ent["end"]),
            "text": text[int(ent["start"]):int(ent["end"])],
            "kind": "person",
        })
    return spans


def _mention_spans(text: str) -> list[dict]:
    """Find ``@handle`` mentions by regex. Independent of NER —
    runs even when NER is disabled or the model failed to load."""
    if not text:
        return []
    return [
        {
            "start": m.start(),
            "end": m.end(),
            "text": m.group(),
            "kind": "mention",
        }
        for m in MENTION_RE.finditer(text)
    ]


def _merge_spans(spans: list[dict]) -> list[dict]:
    """Sort spans by start offset and drop overlaps.

    PERSON spans win over @-mentions on overlap, since a model that
    tags an @-handle as PERSON is making a confident claim about the
    handle being a name. Sorting also makes downstream rendering a
    single left-to-right walk.
    """
    if not spans:
        return spans
    # PERSON before mention at the same start, so person wins overlaps.
    rank = {"person": 0, "mention": 1}
    spans = sorted(spans, key=lambda s: (s["start"], rank.get(s["kind"], 9)))
    out: list[dict] = []
    last_end = -1
    for s in spans:
        if s["start"] < last_end:
            continue  # overlaps the previous (winning) span
        out.append(s)
        last_end = s["end"]
    return out


def extract_spans_for_texts(
    texts: list[str],
    enabled: bool,
    model_name: str,
) -> list[list[dict]]:
    """Compute ``person_spans`` for a batch of post texts.

    Always runs the @-mention regex pass. The NER pass runs only when
    ``enabled`` is True AND the pipeline loads successfully. If the
    pipeline load fails, mentions are still returned — the failure is
    logged once at warning level, not per-post.

    :param texts: Raw post texts (NOT ``text_clean``). Offsets returned
                  by this function index into the strings passed in
                  here, so the dashboard must render the same strings.
    :param enabled: Whether to attempt the NER pass at all. ``False``
                    skips model loading entirely; only @-mentions are
                    returned.
    :param model_name: HF model id for the NER pipeline.
    :returns: One spans list per input text, aligned by index. Each
              list is sorted by ``start`` with no overlaps; entries
              are ``{start, end, text, kind}`` with ``kind`` being
              either ``"person"`` or ``"mention"``.
    """
    ner_pipe = _load_pipeline(model_name) if enabled else None
    if enabled and ner_pipe is None:
        logging.warning(
            "Continuing without NER; @-mentions will still be tagged.")

    out: list[list[dict]] = []
    for text in texts:
        spans = _mention_spans(text)
        if ner_pipe is not None:
            spans = spans + _ner_spans(text, ner_pipe)
        out.append(_merge_spans(spans))
    return out