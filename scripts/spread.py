"""
Stage 2: per-account keyword extraction and cross-account spread tracking.

What this script does
---------------------
1. For each account, extracts the most characteristic keywords using
   class-based TF-IDF (each account is treated as a "class"). The result
   is terms that are frequent in this account's posts AND relatively
   rare across the other accounts — i.e. what this account actually
   distinctively talks about.

2. Optionally takes a list of user-supplied keywords of interest. With
   --expand, finds their "same lexique" (semantically similar terms in
   the corpus vocabulary) using sentence-transformer embeddings.

3. For every tracked keyword (auto + user + expansions), measures
   cross-account spread:
     - which accounts use it
     - when each account first used it
     - days between the first account's adoption and each other's
     - post count per account
     - weekly volume across all accounts

Expected layout (script lives in scripts/):
    <repo>/
      scripts/spread.py
      data/synthetic_posts.jsonl
      output/

Outputs (in <repo>/output/):
    account_keywords.json     per-account ranked keywords with c-TF-IDF scores
    keyword_spread.json       per-keyword spread metrics + timeline
    keyword_expansions.json   (only with --expand) user keyword neighbours

Why this split: stage 1 (topics.py.py) asks "what topics are being
discussed?" — clusters of posts. Stage 2 asks "what specific terms is
each account using, and are those terms moving between accounts?" —
which is what brand-spread analysis actually needs. Stage 3a
(timeline.py) renders the timeline produced here as a chart.
"""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING


import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.metrics.pairwise import cosine_similarity


if TYPE_CHECKING:
    from bertopic import BERTopic

from _french import FRENCH_EMBED_MODEL, FRENCH_STOPWORDS, FRENCH_TOKEN_PATTERN

from _io_utils import (
    build_parser,
    configure_hf_env,
    load_posts,
    log_args,
    log_hf_env,
)

from _defaults import STAGE2_DEFAULTS

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

EMBED_MODEL = FRENCH_EMBED_MODEL


# --- Per-account keyword extraction ---------------------------------------

def per_account_keywords(
    df: pd.DataFrame,
    top_k: int,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
) -> tuple[dict[str, list[dict]], CountVectorizer, list[str]]:
    """Extract the top-K most distinctive keywords per account.

    Each account is treated as a single "class" document; class-based
    TF-IDF (TF normalised within an account × IDF across accounts) then
    surfaces terms that are frequent in this account AND relatively rare
    in the others.

    :returns: ``(keywords_by_account, vectorizer, vocab)`` where
              ``keywords_by_account`` is ``{account_id: [{keyword, score}, ...]}``
              sorted by score descending.
    """
    # Aggregate posts per account → one big doc per account
    grouped = df.groupby("account_id")["text_clean"].apply(" ".join).sort_index()
    accounts = grouped.index.tolist()
    docs = grouped.tolist()

    cv = CountVectorizer(
        ngram_range=ngram_range,
        min_df=min_df,
        stop_words=FRENCH_STOPWORDS,
        token_pattern=FRENCH_TOKEN_PATTERN,
    )
    X = cv.fit_transform(docs)  # (n_accounts, n_terms), per-account term counts

    # c-TF-IDF: TF normalised within account × IDF across accounts.
    # BERTopic ships its own ClassTfidfTransformer but plain sklearn
    # TfidfTransformer treating-each-account-as-a-doc is the same idea
    # and one fewer moving part.
    tfidf = TfidfTransformer(sublinear_tf=True)
    Y = tfidf.fit_transform(X)

    vocab = cv.get_feature_names_out().tolist()
    out: dict[str, list[dict]] = {}
    for i, acct in enumerate(accounts):
        scores = Y[i].toarray().flatten()
        nonzero = scores.nonzero()[0]
        ranked = sorted(nonzero, key=lambda j: -scores[j])[:top_k]
        out[acct] = [
            {"keyword": str(vocab[j]), "score": float(scores[j])}
            for j in ranked
        ]
    return out, cv, vocab


# --- Optional semantic expansion ------------------------------------------

def _load_embedder():
    """Load sentence-transformer with a friendly error if cache is empty.

    HuggingFace cache and offline-mode settings are picked up from the
    environment, configured by :func:`_io_utils.configure_hf_env`.
    """
    from sentence_transformers import SentenceTransformer
    try:
        return SentenceTransformer(EMBED_MODEL)
    except OSError as e:
        offline = os.environ.get("HF_HUB_OFFLINE") == "1"
        cache = os.environ.get("HF_HOME", "~/.cache/huggingface (default)")
        raise SystemExit(
            f"Failed to load '{EMBED_MODEL}' for --expand.\n"
            f"  Cache location: {cache}\n"
            f"  Offline mode:   {offline}\n"
            f"Fixes:\n"
            f"  - Drop --local-only (first run needs network), or\n"
            f"  - Pre-populate the cache: "
            f"python {Path(__file__).name} --download-only --expand "
            f"--cache-dir <path>, or\n"
            f"  - Drop --expand (per-account keywords and spread still work).\n"
            f"Underlying error: {e}"
        ) from e


def expand_keywords(
    user_keywords: list[str],
    vocab: list[str],
    n_neighbors: int,
) -> dict[str, list[dict]]:
    """For each user keyword, find top-N semantically similar terms in vocab."""
    if not user_keywords:
        return {}

    user_lower = {kw.lower() for kw in user_keywords}
    candidates = [t for t in vocab if t.lower() not in user_lower]
    if not candidates:
        return {kw: [] for kw in user_keywords}

    embedder = _load_embedder()
    logging.info("Embedding %d user keywords and %d candidate terms ...",
                 len(user_keywords), len(candidates))
    user_emb = embedder.encode(user_keywords, show_progress_bar=False,
                               convert_to_numpy=True)
    vocab_emb = embedder.encode(candidates, show_progress_bar=False,
                                convert_to_numpy=True)
    sims = cosine_similarity(user_emb, vocab_emb)

    out: dict[str, list[dict]] = {}
    for i, kw in enumerate(user_keywords):
        order = sims[i].argsort()[::-1][:n_neighbors]
        out[kw] = [
            {"term": candidates[j], "similarity": float(sims[i][j])}
            for j in order
        ]
    return out


# --- Cross-account spread -------------------------------------------------

def _keyword_pattern(kw: str) -> re.Pattern[str]:
    """Word-boundary match for single words; substring for multi-word phrases."""
    # Multi-word phrases like "organic cotton": match the literal substring,
    # case-insensitive. Word boundaries break for phrases containing spaces.
    if " " in kw or "-" in kw:
        return re.compile(re.escape(kw), re.IGNORECASE)
    return re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE)


def keyword_spread(df: pd.DataFrame, keywords: list[str]) -> dict[str, dict]:
    """Compute cross-account spread metrics for each keyword.

    For each keyword:
        total_posts, n_accounts, originator, origin_time,
        adoption_timeline: [{account, first_post_at, days_after_origin, post_count}],
        weekly_volume:     [{week_starting, post_count}]
    """
    df = df.sort_values("posted_at_dt").reset_index(drop=True)
    out: dict[str, dict] = {}

    for kw in keywords:
        pattern = _keyword_pattern(kw)
        mask = df["text_clean"].str.contains(pattern, regex=True, na=False)
        hits = df[mask]

        if hits.empty:
            out[kw] = {
                "total_posts": 0,
                "n_accounts": 0,
                "originator": None,
                "origin_time": None,
                "adoption_timeline": [],
                "weekly_volume": [],
            }
            continue

        origin_time = hits["posted_at_dt"].min()

        per_acct = []
        for acct, sub in hits.groupby("account_id"):
            first = sub["posted_at_dt"].min()
            per_acct.append({
                "account_id": str(acct),
                "first_post_at": first.isoformat(),
                "days_after_origin": round(
                    (first - origin_time).total_seconds() / 86400, 2),
                "post_count": int(len(sub)),
            })
        per_acct.sort(key=lambda r: r["days_after_origin"])

        # Weekly volume across all accounts (week starts Monday)
        weekly = (
            hits.set_index("posted_at_dt")
                .groupby(pd.Grouper(freq="W-MON"))["post_id"]
                .count()
        )
        weekly_volume = [
            {"week_starting": week.date().isoformat(), "post_count": int(count)}
            for week, count in weekly.items() if count > 0
        ]

        out[kw] = {
            "total_posts": int(len(hits)),
            "n_accounts": int(hits["account_id"].nunique()),
            "originator": per_acct[0]["account_id"],
            "origin_time": origin_time.isoformat(),
            "adoption_timeline": per_acct,
            "weekly_volume": weekly_volume,
        }
    return out


# --- Entrypoint -----------------------------------------------------------

def _parse_user_keywords(spec: str | None) -> list[str]:
    """Accept either a comma-separated string or a path to a one-per-line file."""
    if not spec:
        return []
    p = Path(spec).expanduser()
    if p.exists() and p.is_file():
        return [
            line.strip()
            for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    return [k.strip() for k in spec.split(",") if k.strip()]


def main() -> None:
    """Command-line entrypoint.

    Note: the shared ``build_parser`` declares flags this script does not
    act on (``--outdir`` is used; ``--output``, ``--spread``, ``--embedder``,
    ``--min-topic-size``, ``--seed-keywords``, ``--seed-keywords-file``,
    ``--min-accounts``, ``--top-n``, ``--keywords`` are silently ignored).
    Trade-off for a single shared parser.
    """
    args = build_parser(
        STAGE2_DEFAULTS).parse_args()
    log_args(args)
    configure_hf_env(args)
    # Only enforce strict-offline when the user has actually opted into the
    # embedder path. Without --expand, this stage doesn't touch HF at all,
    # so an empty cache should not be fatal.
    log_hf_env(strict=args.local_only and args.expand)

    if args.download_only:
        if not args.expand:
            logging.info("--download-only without --expand has nothing to "
                         "download for this stage; exiting.")
            return
        logging.info("Pre-downloading %s ...", EMBED_MODEL)
        _load_embedder()  # triggers download into HF_HOME
        logging.info("Done. Cache at %s",
                     os.environ.get("HF_HOME", "~/.cache/huggingface"))
        return

    if not args.input.exists():
        raise SystemExit(f"Input file not found: {args.input}")
    args.outdir.mkdir(parents=True, exist_ok=True)

    df = load_posts(args.input)
    # posted_at_dt is needed for the spread timeline analysis. Done here
    # rather than in _io_utils.load_posts so stages that don't need it
    # don't pay the parsing cost. Idempotent if _io_utils ever starts
    # producing this column itself.
    df["posted_at_dt"] = pd.to_datetime(df["posted_at"], utc=True)
    logging.info("Loaded %d posts across %d accounts.",
                 len(df), df["account_id"].nunique())

    # 1. Per-account keywords
    logging.info("Extracting top-%d keywords per account ...",
                 args.top_k_per_account)
    kw_by_account, _vectorizer, vocab = per_account_keywords(
        df, top_k=args.top_k_per_account)
    (args.outdir / "account_keywords.json").write_text(
        json.dumps(kw_by_account, indent=2, ensure_ascii=False),
        encoding="utf-8")
    for acct, kws in kw_by_account.items():
        preview = ", ".join(k["keyword"] for k in kws[:5])
        logging.info("  %s: %s ...", acct, preview)

    # 2. Optional user keywords + expansion
    user_keywords = _parse_user_keywords(args.user_keywords)
    if user_keywords:
        logging.info("User-supplied keywords: %s", user_keywords)

    expansions: dict[str, list[dict]] = {}
    if args.expand:
        if not user_keywords:
            logging.warning("--expand has no effect without --user-keywords; "
                            "skipping expansion.")
        else:
            expansions = expand_keywords(user_keywords, vocab, args.n_neighbors)
            (args.outdir / "keyword_expansions.json").write_text(
                json.dumps(expansions, indent=2, ensure_ascii=False),
                encoding="utf-8")
            for kw, neighbors in expansions.items():
                preview = ", ".join(f"{n['term']}({n['similarity']:.2f})"
                                    for n in neighbors[:3])
                logging.info("  %s ~ %s", kw, preview)

    # 3. Build tracking set + compute spread
    # auto-extracted (deduped across accounts) ∪ user ∪ expansion neighbours
    tracked: set[str] = set()
    for kws in kw_by_account.values():
        tracked.update(k["keyword"] for k in kws)
    tracked.update(user_keywords)
    for neighbors in expansions.values():
        tracked.update(n["term"] for n in neighbors)
    tracked_list = sorted(tracked)
    logging.info("Tracking spread for %d keywords ...", len(tracked_list))

    spread = keyword_spread(df, tracked_list)
    (args.outdir / "keyword_spread.json").write_text(
        json.dumps(spread, indent=2, ensure_ascii=False),
        encoding="utf-8")

    # Quick summary: which keywords appear in >1 account (real "spread")
    multi = [(kw, info) for kw, info in spread.items() if info["n_accounts"] > 1]
    multi.sort(key=lambda kv: (-kv[1]["n_accounts"], -kv[1]["total_posts"]))
    logging.info("Keywords appearing in >1 account: %d", len(multi))
    for kw, info in multi[:10]:
        logging.info("  %-25s  %d accounts, %d posts, originator=%s",
                     kw, info["n_accounts"], info["total_posts"],
                     info["originator"])

    logging.info("Wrote outputs to %s/", args.outdir)


if __name__ == "__main__":
    main()
