"""Shared I/O for the brand-spread pipeline. (Named `_io_utils` to avoid collision with the stdlib C extension `_io`.)

Single source of truth for the JSONL loader, text cleaning, per-account
follower-history extraction with point-in-time lookup, and the
``accounts.json`` sidecar reader/writer. All three pipeline stages
(``analyze_topics.py``, ``extract_keywords.py``, ``visualize_bubbles.py``)
import from here so a change to the data-contract defaults touches one place.

See data_contract.md for the authoritative schemas.
"""
from __future__ import annotations
import json
import logging
import re
from pathlib import Path
from typing import Iterable

import argparse
import os
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)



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
