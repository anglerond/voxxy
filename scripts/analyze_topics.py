"""
Stage 1: topic extraction.

Reads a JSONL of posts, clusters them into topics with BERTopic, and emits:
    - topics.json           one record per topic (id, top terms, size, exemplars)
    - post_topics.jsonl     one record per post
    - account_topic_mix.json    per-account topic distribution
    - topic_barchart.html   visual sanity check

Expected layout (script lives in scripts/):
    <repo>/
      scripts/analyze_topics.py
      data/synthetic_posts.jsonl
      outputs/

All processing is local. On first run the sentence-transformer model is
downloaded (~450MB); subsequent runs are offline. Use --cache-dir to point
the whole HF stack at a chosen location, --local-only to forbid network
access (cache must be populated), and --download-only to pre-populate the
cache without running the rest of the pipeline.
    python scripts/analyze_topics.py --download-only --cache-dir ./models
    python scripts/analyze_topics.py --cache-dir ./models --local-only

Design notes:
    - We intentionally do not lemmatize or strip hashtags. Hashtags are
      strong topical signal in social posts. We do strip URLs and bare
      @mentions because they add noise without semantic content.
    - We use sentence-transformer embeddings + UMAP + HDBSCAN
      (BERTopic defaults). Short posts cluster well with this combo;
      LDA is a worse fit for caption-length text.
    - On real data the volumes will be larger and we'll switch to
      online/incremental BERTopic. For now batch is fine.
"""


# --- HF stack configuration MUST run before any HF-touching import ---------
# transformers / huggingface_hub / sentence-transformers read these env vars
# at import time and during model loads. Setting them via SentenceTransformer
# kwargs only covers part of the stack; env vars cover all of it.
import argparse
import os
from pathlib import Path

def _bootstrap_hf_env() -> argparse.Namespace:
    """Pre-parse HuggingFace-relevant flags and set environment variables.

    This must run **before** any HuggingFace library is imported because
    ``transformers``, ``huggingface_hub`` and ``sentence-transformers``
    read ``HF_HOME``, ``HF_HUB_OFFLINE`` and ``TRANSFORMERS_OFFLINE`` at
    import time. Passing ``cache_folder`` to ``SentenceTransformer`` alone
    only configures part of the stack; the env vars cover all of it.

    Recognized flags (consumed silently here, re-declared in :func:`main`
    for ``--help`` output):

    * ``--cache-dir <path>`` — root of the HF cache layout (sets
      ``HF_HOME`` and ``SENTENCE_TRANSFORMERS_HOME``).
    * ``--local-only`` — forbid network access (sets ``HF_HUB_OFFLINE``
      and ``TRANSFORMERS_OFFLINE``).
    * ``--download-only`` — declared so ``parse_known_args`` doesn't
      complain; handled by :func:`main`.

    :returns: The parsed early namespace. Returned for symmetry; the rest
              of the module reads env vars rather than this object.
    :rtype: argparse.Namespace
    """
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--cache-dir")
    p.add_argument("--local-only", action="store_true")
    p.add_argument("--download-only", action="store_true")
    early, _ = p.parse_known_args()

    if early.cache_dir:
        cache = Path(early.cache_dir).expanduser().resolve()
        cache.mkdir(parents=True, exist_ok=True)
        # HF_HOME is the root of the whole HF cache layout
        # (HF_HOME/hub, HF_HOME/sentence_transformers, etc.).
        os.environ["HF_HOME"] = str(cache)
        # Belt-and-braces for older sentence-transformers releases:
        os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(cache)

    if early.local_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    return early





# --------------------------------------------------------------------------

import json
import logging
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from bertopic import BERTopic
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from umap import UMAP
from hdbscan import HDBSCAN

from _french import FRENCH_EMBED_MODEL, FRENCH_STOPWORDS, FRENCH_TOKEN_PATTERN
from _io_utils import (
    clean,
    load_posts,
    account_metadata,
    write_accounts,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

EMBED_MODEL = FRENCH_EMBED_MODEL
_EARLY = _bootstrap_hf_env()  # must run before any HF import

# --- Embedding -------------------------------------------------------------

def _load_sentence_transformer():
    """Load the configured sentence-transformer embedder.

    On failure (typically: offline mode with an empty cache) this
    converts the underlying :class:`OSError` into a :class:`SystemExit`
    with a guidance message that names the cache location, the offline
    flag state, and the three plausible fixes.

    The model name is taken from :data:`EMBED_MODEL`, which is sourced
    from :mod:`_french`.

    :returns: A loaded model ready for ``.encode(...)``.
    :rtype: sentence_transformers.SentenceTransformer
    :raises SystemExit: If the model cannot be loaded.
    """
    from sentence_transformers import SentenceTransformer
    try:
        return SentenceTransformer(EMBED_MODEL)
    except OSError as e:
        offline = os.environ.get("HF_HUB_OFFLINE") == "1"
        cache = (
            _EARLY.cache_dir
            if _EARLY.cache_dir
            else "~/.cache/huggingface (default — pass --cache-dir to override)"
        )
        msg = [
            f"Failed to load '{EMBED_MODEL}'.",
            f"  Cache location: {cache}",
            f"  Offline mode:   {offline}",
            "Fixes:",
            "  - First run: drop --local-only so the model can download.",
            f"  - Or pre-populate the cache: "
            f"python {Path(__file__).name} --download-only --cache-dir <path>",
            "  - Or verify the cache directory actually contains the model files.",
            f"Underlying error: {e}",
        ]
        raise SystemExit("\n".join(msg)) from e


def embed_minilm(texts: list[str]) -> np.ndarray:
    """Embed texts with the production sentence-transformer.

    HuggingFace cache and offline-mode settings are picked up from the
    environment, configured by :func:`_bootstrap_hf_env`.

    :param texts: One string per document to embed.
    :type texts: list[str]
    :returns: Dense embedding matrix of shape ``(len(texts), embed_dim)``.
    :rtype: numpy.ndarray
    :raises SystemExit: Propagated from :func:`_load_sentence_transformer`
                        if the model cannot be loaded.
    """
    model = _load_sentence_transformer()
    return model.encode(texts, show_progress_bar=False, convert_to_numpy=True)


def embed_tfidf(texts: list[str], n_components: int = 50) -> np.ndarray:
    """Embed texts with TF-IDF + TruncatedSVD as an offline fallback.

    Lower quality than the sentence-transformer backend but requires no
    downloads. Useful for CI runs, quick local iteration, and verifying
    the rest of the pipeline is wired correctly.

    Uses the French stopword list and Unicode-aware token pattern from
    :mod:`_french`.

    :param texts: One string per document to embed.
    :type texts: list[str]
    :param n_components: Target SVD output dimension. Automatically
                         clamped to ``min(n_components, n_terms - 1,
                         n_texts - 1)`` to satisfy SVD's shape
                         constraints on small corpora.
    :type n_components: int
    :returns: Dense embedding matrix of shape
              ``(len(texts), effective_n_components)``.
    :rtype: numpy.ndarray
    """
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2,
        stop_words=FRENCH_STOPWORDS,
        token_pattern=FRENCH_TOKEN_PATTERN,
    )
    X = tfidf.fit_transform(texts)
    n_components = min(n_components, X.shape[1] - 1, X.shape[0] - 1)
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    return svd.fit_transform(X)


def embed(texts: list[str], backend: str) -> np.ndarray:
    """Dispatch to the requested embedding backend.

    :param texts: One string per document to embed.
    :type texts: list[str]
    :param backend: Backend name. One of:

                    * ``"minilm"`` — sentence-transformer (needs HF on
                      first run); see :func:`embed_minilm`.
                    * ``"tfidf"`` — offline TF-IDF + SVD fallback;
                      see :func:`embed_tfidf`.
    :type backend: str
    :returns: Dense embedding matrix.
    :rtype: numpy.ndarray
    :raises ValueError: If ``backend`` is not one of the supported names.
    """
    if backend == "minilm":
        return embed_minilm(texts)
    if backend == "tfidf":
        return embed_tfidf(texts)
    raise ValueError(f"unknown embedder: {backend}")


# --- Preprocessing & I/O ---------------------------------------------------
# clean() and load_posts() now live in _io. See data_contract.md §6.5.


# --- Topic modeling --------------------------------------------------------

def fit_topics(texts: list[str], embeddings: np.ndarray,
               min_topic_size: int = 8) -> tuple[BERTopic, list[int]]:
    """Fit a BERTopic model on pre-computed embeddings.

    Configures BERTopic with parameters tuned for small-to-medium social
    datasets (around 100–1000 documents):

    * UMAP with ``n_neighbors = min(10, n_docs - 1)`` and 5 components
    * HDBSCAN with EOM cluster selection and ``min_cluster_size`` equal
      to ``min_topic_size``
    * A French CountVectorizer for c-TF-IDF topic labelling, using the
      shared stopwords and token pattern from :mod:`_french`
    * ``language="multilingual"`` so BERTopic does not strip accents
      from generated topic labels

    :param texts: Original document strings, used by the vectorizer for
                  topic labelling. Must be the same length and ordering
                  as ``embeddings``.
    :type texts: list[str]
    :param embeddings: Pre-computed dense embeddings matching ``texts``.
                       Passed directly to BERTopic; the model's own
                       ``embedding_model`` is set to ``None`` so that
                       the choice of backend stays explicit at the
                       caller.
    :type embeddings: numpy.ndarray
    :param min_topic_size: Smallest cluster size considered a topic.
                           With ~100 documents, ``8`` is reasonable;
                           raise this for larger corpora.
    :type min_topic_size: int
    :returns: A tuple ``(fitted_model, topic_assignments)`` where
              ``topic_assignments[i]`` is the topic id for ``texts[i]``,
              with ``-1`` marking outliers.
    :rtype: tuple[bertopic.BERTopic, list[int]]
    """
    n_neighbors = min(10, max(2, len(texts) - 1))
    umap_model = UMAP(n_neighbors=n_neighbors, n_components=5, min_dist=0.0,
                      metric="cosine", random_state=42)
    hdbscan_model = HDBSCAN(min_cluster_size=min_topic_size,
                            metric="euclidean",
                            cluster_selection_method="eom",
                            prediction_data=True)
    vectorizer = CountVectorizer(
        stop_words=FRENCH_STOPWORDS,
        token_pattern=FRENCH_TOKEN_PATTERN,
        ngram_range=(1, 2),
        min_df=2,
    )
    model = BERTopic(
        language="multilingual",  # disables BERTopic's internal ASCII-only
                                  # regex used for topic-label generation
        embedding_model=None,  # we pass precomputed embeddings
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer,
        calculate_probabilities=False,
        verbose=False,
    )
    topics, _ = model.fit_transform(texts, embeddings=embeddings)
    return model, topics


def topic_records(model: BERTopic, df: pd.DataFrame, topics: list[int]
                  ) -> list[dict]:
    """Build a serializable record per discovered topic.

    Each record contains the topic id, a short human-readable label
    derived from the top three terms (the outlier bucket gets the
    fixed label ``"(outliers)"``), the cluster size, the top ten
    terms, and up to three exemplar posts.

    :param model: A fitted BERTopic model.
    :type model: bertopic.BERTopic
    :param df: DataFrame as returned by :func:`load_posts`. Must contain
               a ``text`` column used to surface exemplars.
    :type df: pandas.DataFrame
    :param topics: Topic assignment per row, as produced by
                   :func:`fit_topics`. Same length and order as ``df``.
    :type topics: list[int]
    :returns: One dict per topic, in BERTopic's default ordering, ready
              for JSON serialization.
    :rtype: list[dict]
    """
    df = df.copy()
    df["topic_id"] = topics
    out: list[dict] = []
    info = model.get_topic_info()
    for _, row in info.iterrows():
        tid = int(row["Topic"])
        terms = _topic_terms(model, tid)
        if tid == -1:
            label = "(outliers)"
        else:
            label = " / ".join(w for w, _ in terms[:3])
        exemplars = (
            df.loc[df["topic_id"] == tid, "text"]
            .head(3)
            .tolist()
        )
        out.append({
            "topic_id": tid,
            "label": label,
            "size": int(row["Count"]),
            "top_terms": [w for w, _ in terms[:10]],
            "exemplars": exemplars,
        })
    return out


def _topic_terms(model: BERTopic, tid: int) -> list[tuple[str, float]]:
    """Normalize :meth:`bertopic.BERTopic.get_topic`'s return value.

    BERTopic is typed as
    ``-> Union[Mapping[str, Tuple[str, float]], bool]``, but in practice
    it returns:

    * ``list[tuple[str, float]]`` for known topics with a representation
    * ``False`` for unknown topic ids **and** for topic ``-1`` (the
      outlier bucket)

    This helper hides both the inaccurate type stub and the
    ``False``-vs-list branching behind a uniform ``list`` contract.

    :param model: A fitted BERTopic model.
    :type model: bertopic.BERTopic
    :param tid: Topic id to look up. ``-1`` is accepted and returns an
                empty list.
    :type tid: int
    :returns: ``(term, c_tfidf_weight)`` pairs sorted by weight
              descending. Empty list when the topic has no representation.
    :rtype: list[tuple[str, float]]
    """
    raw = model.get_topic(tid)
    if not raw:  # False, or empty
        return []
    return list(raw)  # type: ignore[arg-type]


def per_post_records(df: pd.DataFrame, topics: list[int]) -> list[dict]:
    """Build a per-post topic-assignment record stream.

    Output is shaped as a flat list of dicts so it can be written as
    JSONL. Each record carries ``post_id``, ``account_id``, ``platform``,
    ``posted_at``, and the assigned ``topic_id``.

    :param df: DataFrame as returned by :func:`load_posts`.
    :type df: pandas.DataFrame
    :param topics: Topic assignment per row, same length and order as
                   ``df``.
    :type topics: list[int]
    :returns: One dict per post.
    :rtype: list[dict]
    """
    out = []
    for (_, row), t in zip(df.iterrows(), topics):
        out.append({
            "post_id": row["post_id"],
            "account_id": row["account_id"],
            "platform": row["platform"],
            "follower_count": int(row["follower_count"]),
            "posted_at": row["posted_at"],
            "topic_id": int(t),
        })
    return out


def account_topic_mix(post_topics: list[dict]) -> dict:
    """Aggregate per-post topic assignments into per-account counts.

    :param post_topics: Records as produced by :func:`per_post_records`.
                        Each must carry ``account_id`` and ``topic_id``.
    :type post_topics: list[dict]
    :returns: Nested mapping ``{account_id: {topic_id: post_count}}``,
              fully JSON-serializable.
    :rtype: dict
    """
    mix: dict[str, Counter] = defaultdict(Counter)
    for r in post_topics:
        mix[r["account_id"]][r["topic_id"]] += 1
    return {acct: dict(c) for acct, c in mix.items()}


def evaluate_against_ground_truth(df: pd.DataFrame, topics: list[int]) -> None:
    """Log topic-clustering quality vs synthetic ground truth.

    Emits a crosstab of discovered topic id × ground-truth theme and a
    **purity** score. Purity: for each discovered cluster take the size
    of its dominant ground-truth class, sum across clusters, divide by
    the total document count. Higher is better; 1.0 means every cluster
    is pure with respect to the ground-truth labelling.

    Exits quietly when ``_ground_truth_theme`` is absent (i.e. on real
    data), so the call site can be unconditional.

    :param df: DataFrame as returned by :func:`load_posts`. The
               ``_ground_truth_theme`` column is required for any output
               to be produced.
    :type df: pandas.DataFrame
    :param topics: Topic assignment per row, same length and order as
                   ``df``.
    :type topics: list[int]
    :returns: ``None`` — the crosstab and score are written to the
              ``logging`` channel.
    :rtype: None
    """
    if "_ground_truth_theme" not in df.columns:
        return
    df = df.copy()
    df["topic_id"] = topics
    crosstab = pd.crosstab(df["topic_id"], df["_ground_truth_theme"])
    logging.info("Crosstab (rows: discovered topic, cols: ground truth):\n%s",
                 crosstab.to_string())
    purity = crosstab.max(axis=1).sum() / crosstab.values.sum()
    logging.info("Purity vs ground truth: %.3f", purity)


# --- Entrypoint ------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = REPO_ROOT / "data" / "synthetic_posts.jsonl"
DEFAULT_OUTDIR = REPO_ROOT / "outputs"


def main() -> None:
    """Command-line entrypoint.

    Parses arguments, loads posts, embeds them, fits BERTopic, and
    writes ``topics.json``, ``post_topics.jsonl``,
    ``account_topic_mix.json`` and ``topic_barchart.html`` to the
    chosen output directory.

    Special modes:

    * ``--download-only`` triggers an embedder download and exits
      (useful for pre-populating the cache before an offline run).
    * A missing input file is reported with a hint to generate the
      synthetic dataset.

    :returns: ``None`` — outputs go to disk and to the ``logging``
              channel.
    :rtype: None
    :raises SystemExit: If the input file is missing, or via
                        :func:`_load_sentence_transformer` if the
                        embedder cannot be loaded.
    """
    ap = argparse.ArgumentParser(
        description="Stage 1: cluster posts into topics with BERTopic.",
    )
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                    help=f"JSONL of posts (default: {DEFAULT_INPUT})")
    ap.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR,
                    help=f"Output directory (default: {DEFAULT_OUTDIR})")
    ap.add_argument("--min-topic-size", type=int, default=8)
    ap.add_argument("--embedder", choices=["minilm", "tfidf"], default="minilm",
                    help="minilm = sentence-transformer (needs HF first time); "
                         "tfidf = offline fallback, lower quality.")
    ap.add_argument("--cache-dir", type=Path,
                    help="HF cache directory. Sets HF_HOME and "
                         "SENTENCE_TRANSFORMERS_HOME. Example: "
                         "--cache-dir ./models")
    ap.add_argument("--local-only", action="store_true",
                    help="Forbid network access. Cache must be populated first "
                         "(see --download-only).")
    ap.add_argument("--download-only", action="store_true",
                    help="Just download the embedder model into the cache and "
                         "exit. Use to pre-populate cache before --local-only "
                         "runs.")
    args = ap.parse_args()

    if args.download_only:
        if args.embedder != "minilm":
            logging.info("Nothing to download for --embedder %s; exiting.",
                         args.embedder)
            return
        logging.info("Pre-downloading %s ...", EMBED_MODEL)
        _load_sentence_transformer()  # triggers download into HF_HOME
        logging.info("Done. Cache at %s",
                     os.environ.get("HF_HOME", "~/.cache/huggingface"))
        return

    if not args.input.exists():
        raise SystemExit(
            f"Input file not found: {args.input}\n"
            f"Expected layout: <repo>/data/synthetic_posts.jsonl. "
            f"Generate it with: python scripts/synthetic_data.py"
        )

    args.outdir.mkdir(parents=True, exist_ok=True)
    df = load_posts(args.input)
    logging.info("Loaded %d posts from %s", len(df), args.input)

    texts = df["text_clean"].tolist()
    logging.info("Embedding with backend=%s ...", args.embedder)
    embeddings = embed(texts, args.embedder)
    logging.info("  embeddings shape: %s", embeddings.shape)

    logging.info("Fitting BERTopic (min_topic_size=%d) ...", args.min_topic_size)
    model, topics = fit_topics(texts, embeddings,
                               min_topic_size=args.min_topic_size)

    topics_out = topic_records(model, df, topics)
    posts_out = per_post_records(df, topics)
    mix_out = account_topic_mix(posts_out)

    (args.outdir / "topics.json").write_text(
        json.dumps(topics_out, indent=2, ensure_ascii=False),
        encoding="utf-8")
    with (args.outdir / "post_topics.jsonl").open("w", encoding="utf-8") as f:
        for r in posts_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (args.outdir / "account_topic_mix.json").write_text(
        json.dumps(mix_out, indent=2, ensure_ascii=False),
        encoding="utf-8")
    write_accounts(args.outdir / "accounts.json", df)

    try:
        fig = model.visualize_barchart(top_n_topics=10, n_words=8)
        fig.write_html(str(args.outdir / "topic_barchart.html"))
    except Exception as e:
        logging.warning("Visualization skipped: %s", e)

    n_real = sum(1 for t in topics_out if t["topic_id"] != -1)
    logging.info("Discovered %d topics (+ outlier bucket).", n_real)
    for t in topics_out:
        logging.info("  topic %2d  size=%3d  label=%s",
                     t["topic_id"], t["size"], t["label"])
    evaluate_against_ground_truth(df, topics)
    logging.info("Wrote outputs to %s/", args.outdir)


if __name__ == "__main__":
    main()
