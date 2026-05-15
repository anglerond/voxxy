"""
Stage 1: topic extraction.

Reads a JSONL of posts, clusters them into topics with BERTopic, and emits:
    - topics.json               one record per topic (id, top terms, size, exemplars)
    - post_topics.jsonl         one record per post
    - account_topic_mix.json    per-account topic distribution
    - topic_barchart.html       visual sanity check

Expected layout (script lives in scripts/):
    <repo>/
      scripts/analyze_topics.py
      data/synthetic_posts.jsonl
      outputs/

Two embedders are supported, both selected via --embedder:

    python scripts/extract_keywords.py --embedder minilm   # production
    python scripts/extract_keywords.py --embedder tfidf    # offline fallback

With --embedder minilm, the sentence-transformer model is downloaded on
first run (~450MB); subsequent runs are offline. Use --cache-dir to
point the whole HF stack at a chosen location, --local-only to forbid
network access (cache must be populated), and --download-only to
pre-populate the cache without running the rest of the pipeline:

    python scripts/extract_keywords.py --download-only --cache-dir ./models
    python scripts/extract_keywords.py --embedder minilm --cache-dir ./models --local-only

The --embedder tfidf backend is fully offline and requires no downloads;
it ignores --cache-dir, --local-only, and --download-only.

Optionally bias topic discovery toward keywords of interest with
``--seed-keywords`` (comma-separated within a group, groups separated
by ``;``) and/or ``--seed-keywords-file`` (one group per line, blank
lines and ``#``-prefixed lines ignored). The natural BERTopic
clustering still runs; each document's embedding is nudged toward its
nearest seed group (with the corpus mean acting as a fall-through
anchor for documents unrelated to any seed), so seeded topics get
sharpened without suppressing the unseeded ones. Works with both
embedders:

    python scripts/extract_keywords.py --seed-keywords "pizza,pasta;climat,rechauffement"
    python scripts/extract_keywords.py --embedder tfidf --seed-keywords-file ./brand_keywords.txt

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
# transformers / huggingface_hub / sentence-transformers read HF_HOME,
# HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE at import time. bertopic
# transitively imports the HF stack, so _bootstrap_hf_env() has to run
# BEFORE the `from bertopic import BERTopic` line below.
import argparse
import os
from pathlib import Path


def _bootstrap_hf_env() -> None:
    """Pre-parse HF-relevant flags and set environment variables.

    This must run **before** any HuggingFace library is imported because
    ``transformers``, ``huggingface_hub`` and ``sentence-transformers``
    read ``HF_HOME``, ``HF_HUB_OFFLINE`` and ``TRANSFORMERS_OFFLINE`` at
    import time. Passing ``cache_folder`` to ``SentenceTransformer``
    alone only configures part of the stack; the env vars cover all of
    it.

    Recognised flags (consumed silently here, re-declared in
    :func:`_build_parser` for ``--help`` output):

    * ``--cache-dir <path>`` — root of the HF cache layout (sets
      ``HF_HOME`` and ``SENTENCE_TRANSFORMERS_HOME``).
    * ``--local-only`` — forbid network access (sets ``HF_HUB_OFFLINE``
      and ``TRANSFORMERS_OFFLINE``).
    * ``--download-only`` — declared so ``parse_known_args`` doesn't
      complain; handled by :func:`main`.

    :returns: ``None`` — side effects only (environment variables).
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


_bootstrap_hf_env()  # MUST run before the HF-touching imports below

# --------------------------------------------------------------------------

import json
import logging
from collections import Counter, defaultdict
from collections.abc import Callable

import numpy as np
import pandas as pd
from bertopic import BERTopic
from hdbscan import HDBSCAN
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from umap import UMAP

from _french import FRENCH_EMBED_MODEL, FRENCH_STOPWORDS, FRENCH_TOKEN_PATTERN
from _io_utils import load_posts, write_accounts

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

EMBED_MODEL = FRENCH_EMBED_MODEL

# Shared config for the c-TF-IDF labelling vectorizer (CountVectorizer
# inside BERTopic) and the TF-IDF fallback embedder. Kept in one place
# so the two stay consistent: same tokenization rules, same stopwords,
# same n-gram range.
_FRENCH_VEC_KWARGS = dict(
    ngram_range=(1, 2),
    min_df=2,
    stop_words=FRENCH_STOPWORDS,
    token_pattern=FRENCH_TOKEN_PATTERN,
)


# --- Embedding -------------------------------------------------------------

def _load_sentence_transformer():
    """Load the configured sentence-transformer embedder.

    On failure (typically: offline mode with an empty cache) this
    converts the underlying :class:`OSError` into a :class:`SystemExit`
    with a guidance message that names the cache location, the offline
    flag state, and the plausible fixes — including falling back to the
    TF-IDF backend.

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
        cache = os.environ.get(
            "HF_HOME",
            "~/.cache/huggingface (default — pass --cache-dir to override)",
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
            "  - Or fall back to the offline backend: --embedder tfidf.",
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


def _fit_tfidf_pipeline(
    texts: list[str],
    n_components: int = 50,
) -> tuple[np.ndarray, Callable[[list[str]], np.ndarray]]:
    """Fit TF-IDF + TruncatedSVD on ``texts`` and return both the corpus
    embedding matrix and a ``transform`` closure that can embed new
    strings into the same space.

    Used by :func:`embed_tfidf` for the standard path, and by
    :func:`_make_embedder` when seed-keyword groups need to be embedded
    through the corpus-fitted pipeline (re-fitting TF-IDF on the seeds
    alone would put them in a different vocabulary/SVD basis, and the
    cosine similarity between seed and document vectors would be
    meaningless).

    :param texts: Corpus documents to fit on.
    :param n_components: Target SVD output dimension, clamped to
                         ``min(n_components, n_terms - 1, n_texts - 1)``
                         exactly as in :func:`embed_tfidf`.
    :returns: ``(corpus_embeddings, transform)``. Calling
              ``transform(new_texts)`` runs the new texts through the
              already-fitted TF-IDF vectorizer and SVD.
    """
    tfidf = TfidfVectorizer(**_FRENCH_VEC_KWARGS)
    X = tfidf.fit_transform(texts)
    n_components = min(n_components, X.shape[1] - 1, X.shape[0] - 1)
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    corpus_embeddings = svd.fit_transform(X)

    def transform(new_texts: list[str]) -> np.ndarray:
        return svd.transform(tfidf.transform(new_texts))

    return corpus_embeddings, transform


def embed_tfidf(texts: list[str], n_components: int = 50) -> np.ndarray:
    """Embed texts with TF-IDF + TruncatedSVD as an offline fallback.

    Lower quality than the sentence-transformer backend but requires no
    downloads. Useful for CI runs, quick local iteration, and verifying
    the rest of the pipeline is wired correctly.

    Uses :data:`_FRENCH_VEC_KWARGS` (shared with the BERTopic labelling
    vectorizer) so the tokenization rules stay consistent across the
    two embedders.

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
    embeddings, _ = _fit_tfidf_pipeline(texts, n_components)
    return embeddings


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
    raise ValueError(f"unknown embedder: {backend!r}")


# --- Seed-keyword guidance -------------------------------------------------
#
# Optional bias toward user-provided keyword groups. Mirrors BERTopic's
# guided-topic-modeling primitive (`seed_topic_list`), but applied
# ourselves because BERTopic's implementation routes seed embedding
# through `self.embedding_model`, which we set to None to pass
# precomputed embeddings. Doing the boost here keeps the two backends
# (minilm, tfidf) on the same path.

def _make_embedder(
    backend: str,
    corpus_texts: list[str],
) -> tuple[np.ndarray, Callable[[list[str]], np.ndarray]]:
    """Embed the corpus AND return a function to embed new strings in
    the same space.

    The corpus is embedded exactly as :func:`embed` would do it, so this
    is a drop-in upgrade whenever the caller will later need to embed
    additional strings (currently: seed-keyword groups) consistently
    with the corpus.

    * ``minilm``: the same SentenceTransformer instance is reused for
      both calls.
    * ``tfidf``: the TF-IDF vectorizer and SVD are fit once on the
      corpus; the returned closure applies both to new strings.

    :param backend: ``"minilm"`` or ``"tfidf"``.
    :param corpus_texts: Documents to embed.
    :returns: ``(corpus_embeddings, embed_new)``.
    :raises ValueError: If ``backend`` is unknown.
    """
    if backend == "minilm":
        model = _load_sentence_transformer()

        def embed_new(new_texts: list[str]) -> np.ndarray:
            return model.encode(new_texts, show_progress_bar=False,
                                convert_to_numpy=True)

        return embed_new(corpus_texts), embed_new

    if backend == "tfidf":
        corpus_embeddings, embed_new = _fit_tfidf_pipeline(corpus_texts)
        return corpus_embeddings, embed_new

    raise ValueError(f"unknown embedder: {backend!r}")


def _load_seed_groups(
    inline: str | None,
    path: Path | None,
) -> list[list[str]]:
    """Parse seed-keyword groups from the two CLI sources.

    Two formats, both reduce to a list of keyword groups (each group is
    a list of keywords):

    * **Inline** (``--seed-keywords``): groups separated by ``;``,
      keywords within a group separated by ``,``. Example:
      ``"pizza,pasta,risotto;climat,rechauffement"`` → two groups.
    * **File** (``--seed-keywords-file``): one group per non-empty,
      non-comment line; keywords comma-separated within a line. Lines
      starting with ``#`` and blank lines are skipped.

    Both sources may be combined; the file's groups are appended after
    the inline groups in declaration order.

    :param inline: Raw value of ``--seed-keywords`` (or ``None``).
    :param path: Value of ``--seed-keywords-file`` (or ``None``).
    :returns: List of groups. Empty list if both arguments are absent.
    """
    groups: list[list[str]] = []

    def _parse_group_line(line: str) -> list[str]:
        return [kw.strip() for kw in line.split(",") if kw.strip()]

    if inline:
        for raw_group in inline.split(";"):
            kws = _parse_group_line(raw_group)
            if kws:
                groups.append(kws)

    if path is not None:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                kws = _parse_group_line(line)
                if kws:
                    groups.append(kws)

    return groups


def _apply_seed_boost(
    embeddings: np.ndarray,
    seed_groups: list[list[str]],
    embed_new: Callable[[list[str]], np.ndarray],
    weight: tuple[int, int] = (3, 1),
) -> np.ndarray:
    """Pull each document's embedding partway toward its nearest seed
    group.

    Mirrors BERTopic's guided-topic-modeling math:

    1. Join each seed group's keywords into one space-separated string
       and embed that single string. This gives one vector per group.
    2. Append the corpus-mean embedding as an extra "anchor". Documents
       that don't sit near any seed group will get matched to this
       anchor, and blending a vector with the corpus mean barely moves
       it — so natural (unseeded) topics survive the boost.
    3. Assign each document to its highest-cosine-similarity target
       (seed group or anchor).
    4. Replace each document embedding with a weighted average of the
       original and the matched target, defaulting to 3:1 (i.e.
       ``0.75 * doc + 0.25 * target``). The default mirrors BERTopic.

    :param embeddings: Corpus embeddings, shape ``(n_docs, d)``.
    :param seed_groups: List of keyword groups (each a list of strings).
    :param embed_new: Closure that embeds new strings into the same
                      space as ``embeddings`` — typically returned by
                      :func:`_make_embedder`.
    :param weight: ``(w_doc, w_target)`` weights for the blend. Larger
                   ``w_target`` pulls documents more aggressively toward
                   their seed group.
    :returns: Boosted embeddings, same shape as ``embeddings``. The
              original ``embeddings`` array is not modified.
    """
    if not seed_groups:
        return embeddings

    seed_strings = [" ".join(group) for group in seed_groups]
    seed_embeddings = embed_new(seed_strings)
    # Anchor for documents that match no seed group well: the corpus
    # centroid. Blending a vector with the centroid barely moves it.
    anchor = embeddings.mean(axis=0, keepdims=True)
    targets = np.vstack([seed_embeddings, anchor])

    nearest = np.argmax(cosine_similarity(embeddings, targets), axis=1)
    return np.average([embeddings, targets[nearest]], weights=list(weight),
                      axis=0)


# --- Topic modeling --------------------------------------------------------

def fit_topics(texts: list[str], embeddings: np.ndarray,
               min_topic_size: int = 8) -> tuple[BERTopic, list[int]]:
    """Fit a BERTopic model on pre-computed embeddings.

    Configures BERTopic with parameters tuned for small-to-medium social
    datasets (around 100–1000 documents):

    * UMAP with ``n_neighbors = min(10, n_docs - 1)`` and 5 components
    * HDBSCAN with EOM cluster selection and ``min_cluster_size`` equal
      to ``min_topic_size``
    * A French CountVectorizer for c-TF-IDF topic labelling, sharing
      :data:`_FRENCH_VEC_KWARGS` with the TF-IDF fallback embedder
    * ``language="multilingual"`` so BERTopic does not strip accents
      from generated topic labels

    :param texts: Original document strings, used by the vectorizer for
                  topic labelling. Must be the same length and ordering
                  as ``embeddings``.
    :type texts: list[str]
    :param embeddings: Pre-computed dense embeddings matching ``texts``.
                       Passed directly to BERTopic; the model's own
                       ``embedding_model`` is set to ``None`` so the
                       choice of backend stays explicit at the caller.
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
    vectorizer = CountVectorizer(**_FRENCH_VEC_KWARGS)
    model = BERTopic(
        language="multilingual",  # disables BERTopic's internal ASCII-only
                                  # regex used for topic-label generation
        embedding_model=None,     # we pass precomputed embeddings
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
    if not raw:  # False or empty
        return []
    return list(raw)  # type: ignore[arg-type]


def per_post_records(df: pd.DataFrame, topics: list[int]) -> list[dict]:
    """Build a per-post topic-assignment record stream.

    Output is shaped as a flat list of dicts so it can be written as
    JSONL. Each record carries ``post_id``, ``account_id``, ``platform``,
    ``follower_count``, ``posted_at``, and the assigned ``topic_id``.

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


def _build_parser() -> argparse.ArgumentParser:
    """Build the full CLI parser.

    Kept separate from :func:`main` so tests can exercise the parser
    without invoking the pipeline. The three flags also recognised by
    :func:`_bootstrap_hf_env` (``--cache-dir``, ``--local-only``,
    ``--download-only``) are re-declared here purely so they appear in
    ``--help`` output.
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
                         "--cache-dir ./models. Only meaningful with "
                         "--embedder minilm.")
    ap.add_argument("--local-only", action="store_true",
                    help="Forbid network access. Cache must be populated first "
                         "(see --download-only). Only meaningful with "
                         "--embedder minilm.")
    ap.add_argument("--download-only", action="store_true",
                    help="Just download the embedder model into the cache and "
                         "exit. Use to pre-populate cache before --local-only "
                         "runs. No-op for --embedder tfidf.")
    ap.add_argument("--seed-keywords", type=str, default=None,
                    help="Optional seed keywords to bias topic discovery "
                         "toward user-specified subjects. Comma-separated "
                         "within a group; ';' separates groups. Example: "
                         "--seed-keywords 'pizza,pasta;climat,rechauffement'. "
                         "Merged with the natural BERTopic clustering — "
                         "documents far from every seed group are anchored "
                         "to the corpus mean and unaffected. Works with both "
                         "--embedder choices.")
    ap.add_argument("--seed-keywords-file", type=Path, default=None,
                    help="Path to a UTF-8 text file with seed keywords. One "
                         "group per line, comma-separated within a line. "
                         "Blank lines and lines starting with '#' are "
                         "ignored. Can be combined with --seed-keywords; "
                         "both sources are concatenated.")
    return ap


def _write_outputs(outdir: Path, model: BERTopic, df: pd.DataFrame,
                   topics: list[int]) -> list[dict]:
    """Serialize all stage-1 artefacts to ``outdir``.

    Writes ``topics.json``, ``post_topics.jsonl``,
    ``account_topic_mix.json``, ``accounts.json``, and (best-effort)
    ``topic_barchart.html``. The barchart is wrapped in a try/except
    because BERTopic's plotly path can fail on very small corpora; we
    don't want a visualization glitch to discard the JSON outputs.

    :returns: The ``topics_out`` list, so the caller can log a summary.
    :rtype: list[dict]
    """
    topics_out = topic_records(model, df, topics)
    posts_out = per_post_records(df, topics)
    mix_out = account_topic_mix(posts_out)

    (outdir / "topics.json").write_text(
        json.dumps(topics_out, indent=2, ensure_ascii=False),
        encoding="utf-8")
    with (outdir / "post_topics.jsonl").open("w", encoding="utf-8") as f:
        for r in posts_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (outdir / "account_topic_mix.json").write_text(
        json.dumps(mix_out, indent=2, ensure_ascii=False),
        encoding="utf-8")
    write_accounts(outdir / "accounts.json", df)

    try:
        fig = model.visualize_barchart(top_n_topics=10, n_words=8)
        fig.write_html(str(outdir / "topic_barchart.html"))
    except Exception as e:
        logging.warning("Visualization skipped: %s", e)

    return topics_out


def main() -> None:
    """Command-line entrypoint.

    Parses arguments, loads posts, embeds them, fits BERTopic, and
    writes outputs to the chosen directory.

    Special modes:

    * ``--download-only`` triggers an embedder download and exits
      (useful for pre-populating the cache before an offline run). It
      is a no-op for ``--embedder tfidf``.
    * ``--seed-keywords`` and/or ``--seed-keywords-file`` apply a
      guided-topic-modeling boost to the embeddings before BERTopic is
      fitted: each document is pulled partway toward its nearest seed
      group, with the corpus mean acting as an anchor for documents
      that match no group. Natural topics still emerge.
    * A missing input file is reported with a hint to generate the
      synthetic dataset.

    :returns: ``None`` — outputs go to disk and to the ``logging``
              channel.
    :rtype: None
    :raises SystemExit: If the input file is missing, or via
                        :func:`_load_sentence_transformer` if the
                        embedder cannot be loaded.
    """
    args = _build_parser().parse_args()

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

    seed_groups = _load_seed_groups(args.seed_keywords, args.seed_keywords_file)

    texts = df["text_clean"].tolist()
    logging.info("Embedding with backend=%s ...", args.embedder)
    if seed_groups:
        # _make_embedder also gives us the same-space embedder for seeds.
        embeddings, embed_new = _make_embedder(args.embedder, texts)
    else:
        embeddings = embed(texts, args.embedder)
    logging.info("  embeddings shape: %s", embeddings.shape)

    if seed_groups:
        logging.info("Applying seed-keyword boost: %d group(s), %d keyword(s) "
                     "total.",
                     len(seed_groups), sum(len(g) for g in seed_groups))
        for i, group in enumerate(seed_groups):
            logging.info("  seed group %d: %s", i, ", ".join(group))
        embeddings = _apply_seed_boost(embeddings, seed_groups, embed_new)

    logging.info("Fitting BERTopic (min_topic_size=%d) ...", args.min_topic_size)
    model, topics = fit_topics(texts, embeddings,
                               min_topic_size=args.min_topic_size)

    topics_out = _write_outputs(args.outdir, model, df, topics)

    n_real = sum(1 for t in topics_out if t["topic_id"] != -1)
    logging.info("Discovered %d topics (+ outlier bucket).", n_real)
    for t in topics_out:
        logging.info("  topic %2d  size=%3d  label=%s",
                     t["topic_id"], t["size"], t["label"])
    evaluate_against_ground_truth(df, topics)
    logging.info("Wrote outputs to %s/", args.outdir)


if __name__ == "__main__":
    main()