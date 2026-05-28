"""Shared I/O for the brand-spread pipeline. (Named `_io_utils` to avoid collision with the stdlib C extension `_io`.)

Single source of truth for the JSONL loader, text cleaning, per-account
follower-history extraction with point-in-time lookup, and the
``accounts.json`` sidecar reader/writer. All three pipeline stages
(``analyze_topics.py``, ``extract_keywords.py``, ``visualize_bubbles.py``)
import from here so a change to the data-contract defaults touches one place.

See data_contract.md for the authoritative schemas.
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Iterable, Any
import json
import logging


logger = logging.getLogger(__name__)

import pandas as pd
from collections import defaultdict




"""Shared I/O and environment utilities for the analysis scripts.

Keep this module dependency-light (stdlib only at module level) so that
``bootstrap_hf_env`` can be called before any HuggingFace import.
"""


def build_parser(
    defaults: dict[str, Any] | None = None,
    description: str | None = None,
) -> argparse.ArgumentParser:
    """Unified CLI parser for every pipeline stage.

    Every flag any stage uses is declared here. Per-stage scripts pass
    their own ``STAGEN_DEFAULTS`` dict and ignore the flags they don't
    care about. Flags absent from *defaults* fall back to ``None`` via
    the internal ``defaultdict``.

    Trade-off: ``--help`` for any stage shows the full flag list,
    including flags that stage doesn't act on. Benefit: one parser, one
    place to add new flags, no per-stage duplication.

    :param defaults: Mapping from argparse ``dest`` name to default
                     value. Missing keys default to ``None``.
    :param description: Per-stage description shown at the top of
                        ``--help``. If ``None``, a generic placeholder
                        is used.
    """
    d: dict[str, Any] = defaultdict(lambda: None, defaults or {})

    ap = argparse.ArgumentParser(
        description=description or "Brand monitoring pipeline stage.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- I/O ---------------------------------------------------------------
    ap.add_argument("--input",  type=Path, default=d["input"],
                    help="Posts JSONL (stage 1 and 3a input).")
    ap.add_argument("--outdir", type=Path, default=d["outdir"],
                    help="output directory.")
    ap.add_argument("--output", type=Path, default=d["output"],
                    help="output file.")
    ap.add_argument("--spread", type=Path, default=d["spread"],
                    help="keyword_spread.json (stage 3a input from analysis).")

    # --- Stage 1: topic model ---------------------------------------------
    ap.add_argument("--embedder", choices=["minilm", "tfidf"],
                    default=d["embedder"],
                    help="minilm = sentence-transformer (needs HF first time); "
                         "tfidf = offline fallback, lower quality.")
    ap.add_argument("--min-topic-size", type=int, default=d["min_topic_size"],
                    help="Smallest cluster size considered a topic.")

    # --- Stage 1: HuggingFace cache / offline ------------------------------
    ap.add_argument("--cache-dir", type=Path, default=d["cache_dir"],
                    help="HF cache directory. Sets HF_HOME and "
                         "SENTENCE_TRANSFORMERS_HOME. Example: "
                         "--cache-dir ./models. Only meaningful with "
                         "--embedder minilm.")
    ap.add_argument("--local-only", action="store_true",
                    default=d["local_only"],
                    help="Forbid network access. Cache must be populated first "
                         "(see --download-only). Only meaningful with "
                         "--embedder minilm.")
    ap.add_argument("--download-only", action="store_true",
                    default=d["download_only"],
                    help="Download the embedder model into the cache and exit.")

    # --- Stage 1: seeded topic modeling -----------------------------------
    ap.add_argument("--seed-keywords", type=str, default=d["seed_keywords"],
                    help="Optional seed keywords to bias topic discovery "
                         "toward user-specified subjects. Comma-separated "
                         "within a group; ';' separates groups. Example: "
                         "--seed-keywords 'pizza,pasta;climat,rechauffement'. "
                         "Merged with the natural BERTopic clustering — "
                         "documents far from every seed group are anchored "
                         "to the corpus mean and unaffected. Works with both "
                         "--embedder choices.")
    ap.add_argument("--seed-keywords-file", type=Path,
                    default=d["seed_keywords_file"],
                    help="Path to a UTF-8 text file with seed keywords. One "
                         "group per line, comma-separated within a line. "
                         "Blank lines and lines starting with '#' are "
                         "ignored. Can be combined with --seed-keywords; "
                         "both sources are concatenated.")
    
    # --- Stage 2: per-account keywords + semantic expansion --------------
    ap.add_argument("--top-k-per-account", type=int,
                    default=d["top_k_per_account"],
                    help="Stage 2: auto-extract this many keywords per account.")
    ap.add_argument("--user-keywords", type=str, default=d["user_keywords"],
                    help="Stage 2: comma-separated keywords to track, OR path "
                         "to a file with one keyword per line.")
    ap.add_argument("--expand", action="store_true", default=d["expand"],
                    help="Stage 2: for each --user-keywords entry, also track "
                         "its top-N semantic neighbours from the corpus "
                         "vocabulary (requires sentence-transformer).")
    ap.add_argument("--n-neighbors", type=int, default=d["n_neighbors"],
                    help="Stage 2: how many semantic neighbours per user "
                         "keyword (only used with --expand).")

    # --- Stage 3a: keyword timeline ---------------------------------------
    ap.add_argument("--min-accounts", type=int, default=d["min_accounts"],
                    help="Stage 3a: chart only keywords appearing in this many "
                         "accounts.")
    ap.add_argument("--top-n", type=int, default=d["top_n"],
                    help="Stage 3a: at most this many keywords (ranked by total "
                         "post count).")
    ap.add_argument("--keywords", type=str, default=d["keywords"],
                    help="Stage 3a: comma-separated keywords to chart. Overrides "
                         "--top-n / --min-accounts.")
    ap.add_argument("--ner", action="store_true", default=d["ner"],
                    help="Enable PERSON named-entity recognition over post texts. "
                    "Off by default; on adds a CamemBERT-NER pass (~440MB model, "
                    "downloaded on first use into the HF cache).")
    ap.add_argument("--ner-model", type=str, default=d["ner_model"],
                    help=f"HuggingFace model id for NER. Default: {d['ner_model']}. "
                    "Must produce PER or PERSON entity_group labels.")

    return ap



def configure_hf_env(args: argparse.Namespace) -> dict[str, str]:
    """Pre-parse HuggingFace-relevant flags and set environment variables.

    Must be called **before** importing any HuggingFace library
    (``transformers``, ``huggingface_hub``, ``sentence_transformers``),
    because those libraries read ``HF_HOME``, ``HF_HUB_OFFLINE`` and
    ``TRANSFORMERS_OFFLINE`` at import time. Passing ``cache_folder`` to
    ``SentenceTransformer`` alone only configures part of the stack; the
    env vars cover all of it.

    * ``--cache-dir <path>`` — root of the HF cache layout (sets
      ``HF_HOME`` and ``SENTENCE_TRANSFORMERS_HOME``).
    * ``--local-only`` — forbid network access (sets ``HF_HUB_OFFLINE``
      and ``TRANSFORMERS_OFFLINE``).
    * ``--download-only`` — declared so ``parse_known_args`` doesn't
      complain; the caller is responsible for acting on it.

    :returns: ``os.environ.update``, which overwrites whatever was
      previously set. TODO: let an externally-set HF_HOME win 
      (e.g. in CI), swap that line for a per-key os.environ.setdefault(k, v) 
      loop and document the precedence

    :rtype: argparse.Namespace
    """

    env: dict[str, str] = {}

    if args.cache_dir:
        cache = Path(args.cache_dir).expanduser().resolve()
        cache.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(cache)
        os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(cache)

    if args.local_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    
    os.environ.update(env)
    return env



_HF_ENV_VARS = (
    "HF_HOME",
    "SENTENCE_TRANSFORMERS_HOME",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
)


def log_hf_env(strict: bool = False) -> dict[str, str | None]:
    """Log the HuggingFace-relevant environment variables and sanity-check them.

    Call **after** :func:`configure_hf_env` and **before** importing or
    instantiating any HuggingFace model. Inconsistencies are emitted at
    ``WARNING`` level by default, or raised as ``RuntimeError`` when
    *strict* is ``True``.

    :param strict: If ``True``, raise on inconsistencies (typically used
                   when offline mode has been explicitly requested, where
                   an empty cache is a fatal misconfiguration rather than
                   a warning).
    :returns: Snapshot of the env vars (``None`` for unset).
    """
    snapshot: dict[str, str | None] = {
        k: os.environ.get(k) for k in _HF_ENV_VARS
    }

    logger.info("HuggingFace environment:")
    for k, v in snapshot.items():
        logger.info("  %-30s = %s", k, v if v is not None else "<unset>")

    issues: list[str] = []
    hf_home = snapshot["HF_HOME"]
    offline = snapshot["HF_HUB_OFFLINE"] == "1"

    if hf_home:
        home_path = Path(hf_home)
        if not home_path.is_dir():
            issues.append(f"HF_HOME points to a non-existent directory: {hf_home}")
        elif offline and not home_path.is_dir():
            issues.append(
                f"Offline mode requested but {home_path} does not exist — "
                "run with --download-only first to populate the cache."
            )
        elif offline and not any(home_path.iterdir()):
            issues.append(f"Offline mode requested but {home_path} is empty.")
    elif offline:
        issues.append(
            "HF_HUB_OFFLINE=1 but HF_HOME is unset — transformers will look "
            "in the default user cache, which may not contain the model."
        )

    level = logger.error if strict else logger.warning
    for issue in issues:
        level(issue)

    if strict and issues:
        raise RuntimeError(f"HF environment check failed: {issues[0]}")

    return snapshot

def log_args(args: argparse.Namespace, redact: Iterable[str] = ()) -> None:
    """Log the parsed CLI arguments.

    Call right after ``parser.parse_args()``. Useful for reproducibility —
    every run records exactly what it was invoked with — and for
    debugging mismatches between what the user typed and what the parser
    decided after defaults were applied.

    :param redact: Iterable of ``dest`` names whose values should be
                   replaced with ``<redacted>`` in the log output.
                   Use for API tokens, passwords, or anything else you
                   don't want in plaintext log files.
    """
    redact_set = set(redact)
    logger.info("Parsed arguments:")
    for key, value in vars(args).items():
        display = "<redacted>" if (key in redact_set and value is not None) else value
        logger.info("  %-30s = %s", key, display)

# --- text cleaning ---------------------------------------------------------

URL_RE = re.compile(r"https?://\S+")
MENTION_RE = re.compile(r"(?<!\w)@\w+")


def clean(text: str) -> str:
    """Strip URLs and bare ``@mentions``; collapse whitespace.

    Hashtags are preserved deliberately — they carry strong topical signal.
    Every stage uses this so embeddings, c-TF-IDF and keyword matching all
    see the same normalized text.
    """
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    return " ".join(text.split())


# --- JSONL loader ----------------------------------------------------------

def load_posts(path: Path) -> pd.DataFrame:
    """Load a JSONL of posts and apply data-contract defaults.

    Added columns:
      - ``text_clean``               — :func:`clean` applied to ``text``
      - ``posted_at_dt``             — tz-aware UTC datetime
      - ``account_followers_at_dt``  — tz-aware datetime of the
        ``follower_count`` snapshot. Falls back to ``posted_at_dt`` when
        the optional ``account_followers_at`` field is absent.

    Normalized columns:
      - ``platform``       → lowercased; ``"unknown"`` if missing (warns once)
      - ``follower_count`` → ``int``; ``1`` if missing (warns once)

    Timestamps are returned tz-aware. Callers that need tz-naive (e.g. for
    pandas ``date_range`` math) should strip locally with
    ``df["posted_at_dt"].dt.tz_localize(None)``.
    """
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    df = pd.DataFrame(rows)
    df["text_clean"] = df["text"].map(clean)
    df["posted_at_dt"] = pd.to_datetime(df["posted_at"], utc=True)

    if "platform" not in df.columns:
        logger.warning("No 'platform' field in posts; defaulting to 'unknown'. "
                       "See data_contract.md §2.2.")
        df["platform"] = "unknown"
    df["platform"] = df["platform"].fillna("unknown").str.lower()

    if "follower_count" not in df.columns:
        logger.warning("No 'follower_count' field in posts; defaulting to 1 "
                       "(equal-weighted accounts). See data_contract.md §2.2.")
        df["follower_count"] = 1
    df["follower_count"] = df["follower_count"].fillna(1).astype(int)

    # Snapshot timestamp for the follower_count value. When ingestion didn't
    # record it, treat the count as if sampled at posting time — a no-op for
    # single-snapshot-per-account data, and the correct degenerate case for
    # multi-snapshot data.
    if "account_followers_at" in df.columns:
        df["account_followers_at_dt"] = pd.to_datetime(
            df["account_followers_at"], utc=True, errors="coerce"
        )
        missing = df["account_followers_at_dt"].isna()
        if missing.any():
            df.loc[missing, "account_followers_at_dt"] = df.loc[missing, "posted_at_dt"]
    else:
        df["account_followers_at_dt"] = df["posted_at_dt"]

    return df


# --- follower history ------------------------------------------------------

def build_follower_history(df: pd.DataFrame) -> dict[str, list[dict]]:
    """Per-account time-sorted follower-count history.

    Each post contributes one ``(account_followers_at_dt, follower_count)``
    pair. Two passes of deduplication are applied to keep the result minimal:

    1. **Same timestamp:** the latest count wins.
    2. **Consecutive equal counts:** collapsed to a single entry — the
       result is the minimal lossless representation of the time-series.

    For datasets without per-post follower snapshots (the common case),
    every account collapses to a single history entry, and
    :func:`follower_count_at` always returns that count.

    :returns: ``{account_id: [{"at": iso, "count": int}, ...]}``, sorted by
              ``at`` ascending. Empty list if the account has no posts.
    """
    out: dict[str, list[dict]] = {}
    for acct, sub in df.groupby("account_id"):
        dedup = (
            sub.sort_values("account_followers_at_dt")
               .drop_duplicates("account_followers_at_dt", keep="last")
        )
        compressed: list[dict] = []
        last_count: int | None = None
        for ts, c in zip(dedup["account_followers_at_dt"], dedup["follower_count"]):
            count = int(c)
            if count != last_count:
                compressed.append({"at": ts.isoformat(), "count": count})
                last_count = count
        out[str(acct)] = compressed
    return out


def follower_count_at(
    history: list[dict] | None,
    when: pd.Timestamp | str | None,
    default: int = 1,
) -> int:
    """Best estimate of follower count at time ``when``.

    Returns the most recent count whose snapshot timestamp is ``<= when``.
    If ``when`` precedes the earliest entry, returns the earliest count
    (the only available evidence). If ``history`` is empty or ``None``,
    returns ``default``.

    :param history: List of ``{"at": iso, "count": int}`` sorted by ``at``,
                    as produced by :func:`build_follower_history`.
    :param when:    Lookup time. Accepts ``pandas.Timestamp`` (tz-aware or
                    tz-naive — naive is interpreted as UTC) or an ISO 8601
                    string. ``None`` returns ``default``.
    :param default: Fallback when history is empty.
    """
    if not history or when is None:
        return default
    if isinstance(when, str):
        when_ts = pd.to_datetime(when, utc=True)
    else:
        when_ts = pd.Timestamp(when)
        if when_ts.tzinfo is None:
            when_ts = when_ts.tz_localize("UTC")

    best: int | None = None
    for entry in history:
        entry_at = pd.to_datetime(entry["at"], utc=True)
        if entry_at <= when_ts:
            best = int(entry["count"])
        else:
            break  # history is sorted ascending
    if best is None:
        best = int(history[0]["count"])
    return best


# --- accounts.json sidecar -------------------------------------------------

def account_metadata(df: pd.DataFrame) -> dict[str, dict]:
    """Build accounts.json content. See data_contract.md §3.4.

    The ``follower_count`` field is a back-compat alias for
    ``follower_count_latest`` — both carry the latest known value.
    """
    histories = build_follower_history(df)
    out: dict[str, dict] = {}
    for acct, sub in df.groupby("account_id"):
        history = histories.get(str(acct), [])
        mode = sub["platform"].mode()
        platform = str(mode.iat[0]) if not mode.empty else "unknown"

        if history:
            latest = history[-1]
            latest_count = int(latest["count"])
            latest_at = latest["at"]
        else:
            latest_count = int(sub["follower_count"].max())
            latest_at = sub["account_followers_at_dt"].max().isoformat()

        out[str(acct)] = {
            "platform": platform,
            "follower_count": latest_count,            # back-compat alias
            "follower_count_latest": latest_count,
            "follower_count_latest_at": latest_at,
            "follower_history": history,
            "n_posts": int(len(sub)),
            "first_post_at": sub["posted_at_dt"].min().isoformat(),
            "last_post_at": sub["posted_at_dt"].max().isoformat(),
        }
    return out


def load_accounts(path: Path) -> dict[str, dict] | None:
    """Read accounts.json if present, return ``None`` otherwise.

    Useful for stages (like Stage 3) that prefer the sidecar but can fall
    back to deriving metadata from the JSONL.
    """
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_accounts(path: Path, df: pd.DataFrame) -> None:
    """Convenience: build account_metadata and write to path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(account_metadata(df), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
