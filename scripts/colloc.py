"""
Collocation analysis for stage-1 enrichment.

Splits the post-BERTopic collocation work out of topics.py so it can be
tested, called, and re-run independently. The four public functions
mirror what topics.py used to expose inline:

    colloc.topic_collocations(df, topics, topics_out)
    colloc.term_frequencies(df, topics_out)
    colloc.term_post_index(df, topics_out)
    colloc._bigram_pmi(texts)        # underscore: helper, exposed for tests

After BERTopic gives us topics + top terms, this module runs a second
pass to find statistically significant bigram collocations within each
topic, anchored on the topic's top terms. It uses PMI (pointwise mutual
information) with a minimum-count floor to suppress hapax-driven noise.

Also exposes a CLI entry point (``python -m colloc --download-ner``)
that pre-populates the HuggingFace cache with the CamemBERT-NER model.
This is offered here, not in topics.py, because the topics.py pipeline
sets HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE based on its own --local-only
flag and may have already loaded another HF model that mutated the
environment. Doing the NER download in a fresh process (this script)
guarantees a clean env and removes a class of "we couldn't connect"
failures.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from _french import FRENCH_VEC_KWARGS


# Re-exported so topics.py can keep a single source of truth for the
# default NER model id; see ner.py for the live default.
DEFAULT_NER_MODEL = "Jean-Baptiste/camembert-ner"


# --- Collocation core ------------------------------------------------------

def _bigram_pmi(
    texts: list[str],
    min_count: int = 2,
) -> tuple[list[tuple[str, str]], np.ndarray, np.ndarray]:
    """Score bigram collocations by PMI over ``texts``.

    Uses two ``CountVectorizer`` passes (unigram then bigram) sharing the
    project's French tokenization rules. PMI is computed as
    ``log( P(w1, w2) / (P(w1) * P(w2)) )`` with document-frequency
    probabilities (whether two words co-occur in the same post, not how
    many times).

    :param texts: Documents to analyze. Usually the subset of posts
                  belonging to a single topic.
    :param min_count: Minimum document frequency for a bigram to be kept.
                      Filters out single-document accidents.
    :returns: ``(bigrams, pmi_scores, doc_counts)`` aligned by index.
              ``bigrams[i]`` is the ``(w1, w2)`` pair, ``pmi_scores[i]``
              is its PMI, and ``doc_counts[i]`` is how many documents it
              appeared in. Returns three empty arrays if ``texts`` has
              fewer than two non-empty entries.
    """
    texts = [t for t in texts if t and t.strip()]
    if len(texts) < 2:
        return [], np.array([]), np.array([])

    # Unigram doc frequencies (binary: presence per document).
    uni_kwargs = {**FRENCH_VEC_KWARGS, "binary": True, "ngram_range": (1, 1)}
    uni_vec = CountVectorizer(**uni_kwargs)
    try:
        uni_mat = uni_vec.fit_transform(texts)
    except ValueError:
        # Empty vocabulary (all tokens filtered as stopwords / below min_df).
        return [], np.array([]), np.array([])
    uni_df = np.asarray(uni_mat.sum(axis=0)).ravel()
    uni_vocab = uni_vec.vocabulary_  # term -> col index

    # Bigram doc frequencies.
    bi_kwargs = {**FRENCH_VEC_KWARGS, "binary": True, "ngram_range": (2, 2)}
    # min_df enforced post-hoc so we keep the same vocabulary universe.
    bi_vec = CountVectorizer(**bi_kwargs)
    try:
        bi_mat = bi_vec.fit_transform(texts)
    except ValueError:
        return [], np.array([]), np.array([])
    bi_df = np.asarray(bi_mat.sum(axis=0)).ravel()
    bi_terms = bi_vec.get_feature_names_out()

    n_docs = len(texts)
    keep_idx = np.where(bi_df >= min_count)[0]

    bigrams: list[tuple[str, str]] = []
    pmis: list[float] = []
    counts: list[int] = []
    for j in keep_idx:
        w1, w2 = bi_terms[j].split(" ", 1)
        # Both unigrams must be in the unigram vocabulary; if either was
        # filtered (e.g. as a stopword) -> skip the bigram
        # (stopword-flanked bigrams aren't useful collocations).
        if w1 not in uni_vocab or w2 not in uni_vocab:
            continue
        p_w1 = uni_df[uni_vocab[w1]] / n_docs
        p_w2 = uni_df[uni_vocab[w2]] / n_docs
        p_bi = bi_df[j] / n_docs
        if p_w1 <= 0 or p_w2 <= 0 or p_bi <= 0:
            continue
        bigrams.append((w1, w2))
        pmis.append(float(np.log(p_bi / (p_w1 * p_w2))))
        counts.append(int(bi_df[j]))

    return bigrams, np.array(pmis), np.array(counts, dtype=int)


def topic_collocations(
    df: pd.DataFrame,
    topics: list[int],
    topics_out: list[dict],
    min_count: int = 2,
    top_n: int = 20,
) -> list[dict]:
    """For each non-outlier topic, compute significant collocations
    anchored on the topic's top terms.

    Runs after the BERTopic pass. For every topic, restricts the corpus
    to posts assigned to that topic, runs :func:`_bigram_pmi`, and keeps
    bigrams that (a) contain at least one of the topic's top terms and
    (b) appear in at least ``min_count`` posts. The result is sorted by
    PMI descending and truncated to ``top_n``.

    Each retained bigram carries both a per-account aggregate
    (``by_account``) and the list of matching posts (``posts``), so the
    dashboard can show counts AND the actual texts where the bigram
    co-occurs with the topic.

    Bigram-to-post matching uses the same scikit-learn analyzer that
    produced the bigram vocabulary.

    :param df: DataFrame as returned by ``load_posts``. Must contain
               ``text_clean`` and ``account_id``. ``person_spans`` is
               optional; passed through to the dashboard when present.
    :param topics: Topic assignment per row.
    :param topics_out: Topic records produced by ``topic_records``,
                       used to know each topic's top terms.
    :param min_count: Minimum document frequency for a bigram.
    :param top_n: Cap on bigrams returned per topic.
    :returns: One dict per ``(topic, anchor_term)`` pair, with keys
              ``topic_id``, ``label``, ``term``, and ``collocations``.
              Each entry in ``collocations`` is a dict
              ``{bigram, pmi, doc_count, by_account, posts}``, where
              ``posts`` is a list of
              ``{post_id, account_id, platform, text, person_spans}``
              dicts for the posts within the topic that contain the
              bigram.
    """
    df = df.copy()
    df["topic_id"] = topics

    out: list[dict] = []
    for trec in topics_out:
        tid = trec["topic_id"]
        if tid == -1:
            continue
        sub = df[df["topic_id"] == tid]
        if sub.empty:
            continue
        texts = sub["text_clean"].tolist()
        bigrams, pmis, counts = _bigram_pmi(texts, min_count=min_count)
        if not bigrams:
            continue

        top_terms = set(trec["top_terms"])
        per_term: dict[str, list[dict]] = {term: [] for term in trec["top_terms"]}

        # Build the same analyzer the bigram vectorizer used inside
        # _bigram_pmi, so "where does this bigram occur" agrees with
        # "what counts as a bigram". Going through the analyzer
        # normalizes accents, case, and tokenization in lock-step.
        bi_kwargs = {**FRENCH_VEC_KWARGS, "binary": True, "ngram_range": (2, 2)}
        analyzer = CountVectorizer(**bi_kwargs).build_analyzer()

        # Pre-analyze each post once; result is the set of bigrams
        # (as "w1 w2" strings) present in that post. O(n_posts) work,
        # then O(1) lookup per bigram below.
        sub_bigrams: list[set[str]] = [set(analyzer(t)) for t in texts]

        order = np.argsort(-pmis)
        for j in order:
            w1, w2 = bigrams[j]
            phrase = f"{w1} {w2}"
            # Anchor when the bigram itself is a top term, OR when
            # either of its constituent words is. BERTopic's c-TF-IDF
            # default is ngram_range=(1, 2), so top_terms can contain
            # multi-word entries like "smooth coffee"; without the
            # phrase check, a bigram-valued top term never matches
            # anything in (w1, w2) and the dashboard reports "no
            # collocations recorded" even though there are some.
            anchors: list[str] = []
            if phrase in top_terms:
                anchors.append(phrase)
            for t in (w1, w2):
                if t in top_terms:
                    anchors.append(t)
            if not anchors:
                continue
            # Posts (within this topic) whose analyzer output contains
            # this bigram. By construction this matches _bigram_pmi's
            # count: if PMI said the bigram appears in N docs,
            # returns N posts.
            matched_idx = [
                i for i, bset in enumerate(sub_bigrams) if phrase in bset
            ]
            matched = sub.iloc[matched_idx]
            by_account = matched["account_id"].value_counts().to_dict()
            posts = [
                {
                    "post_id": row["post_id"],
                    "account_id": row["account_id"],
                    "platform": row["platform"],
                    "text": row["text"],
                    "person_spans": (row["person_spans"]
                                     if isinstance(row.get("person_spans"), list)
                                     else []),
                }
                for _, row in matched.iterrows()
            ]
            entry = {
                "bigram": phrase,
                "pmi": float(pmis[j]),
                "doc_count": int(counts[j]),
                "by_account": {k: int(v) for k, v in by_account.items()},
                "posts": posts,
            }
            for anchor in anchors:
                if len(per_term[anchor]) < top_n:
                    per_term[anchor].append(entry)

        for term, entries in per_term.items():
            if not entries:
                continue
            out.append({
                "topic_id": tid,
                "label": trec["label"],
                "term": term,
                "collocations": entries,
            })
    return out


def term_frequencies(
    df: pd.DataFrame,
    topics_out: list[dict],
) -> list[dict]:
    """Aggregate document frequency for every top-term across all topics.

    :returns: List of ``{term, frequency, topic_id, label}`` sorted by
              frequency descending. A term that appears as a top term in
              several topics is listed once per topic so the chart can
              colour-code by topic.
    """
    # Collect every unique top term across topics.
    all_terms: list[tuple[str, int, str]] = []  # (term, topic_id, label)
    for trec in topics_out:
        if trec["topic_id"] == -1:
            continue
        for term in trec["top_terms"]:
            all_terms.append((term, trec["topic_id"], trec["label"]))

    if not all_terms:
        return []

    vocab = sorted({t for t, _, _ in all_terms})
    vec_kwargs = {**FRENCH_VEC_KWARGS, "binary": True, "vocabulary": vocab}
    # Drop min_df/max_df since vocabulary is forced.
    vec_kwargs.pop("min_df", None)
    vec_kwargs.pop("max_df", None)
    vec = CountVectorizer(**vec_kwargs)
    mat = vec.fit_transform(df["text_clean"].tolist())
    freqs = dict(zip(vec.get_feature_names_out(),
                     np.asarray(mat.sum(axis=0)).ravel()))

    out = []
    for term, tid, label in all_terms:
        out.append({
            "term": term,
            "frequency": int(freqs.get(term, 0)),
            "topic_id": tid,
            "label": label,
        })
    out.sort(key=lambda r: -r["frequency"])
    return out


def term_post_index(
    df: pd.DataFrame,
    topics_out: list[dict],
) -> dict[str, list[dict]]:
    """Build ``term -> [post records]`` for the dashboard to show the
    full text of every post containing a frequent term.

    Multi-word top terms (bigrams produced by BERTopic's c-TF-IDF)
    are matched the same way the topic-modelling vectorizer counted
    them: by running each post through a matching ``CountVectorizer``
    analyzer and checking n-gram membership. This avoids a class of
    false-negatives where a literal substring search misses a bigram
    that the analyzer would have produced (because the pipeline's
    ``text_clean`` normalization and the vectorizer's analyzer don't
    always produce the same spacing).

    :returns: Mapping from term to a list of
              ``{post_id, account_id, platform, text, person_spans}``
              records.
    """
    all_terms = sorted({
        term
        for trec in topics_out
        if trec["topic_id"] != -1
        for term in trec["top_terms"]
    })
    if not all_terms:
        return {}

    # Detect the max n-gram size in the top-terms list. Unigrams have
    # no space; bigrams have one; in principle BERTopic can emit
    # higher n-grams but its default is 1-2. Configure the analyzer
    # to cover the actual range present so we don't over- or
    # under-tokenize.
    max_n = max(len(term.split()) for term in all_terms)
    vec_kwargs = {**FRENCH_VEC_KWARGS, "ngram_range": (1, max_n)}
    # The vocabulary trick: forcing CountVectorizer's vocabulary to
    # our top-terms list means fit_transform will only emit columns
    # for those exact n-grams. min_df/max_df must be dropped because
    # they don't make sense with a forced vocabulary.
    vec_kwargs.pop("min_df", None)
    vec_kwargs.pop("max_df", None)
    vec_kwargs["vocabulary"] = list(all_terms)
    vec = CountVectorizer(**vec_kwargs)

    # binary=True so the result is "does the post contain this
    # n-gram?" rather than "how many times". The dashboard's
    # "Posts containing 'X'" panel is a membership view, not a
    # frequency view.
    vec.binary = True
    mat = vec.fit_transform(df["text_clean"].tolist())
    # mat is (n_posts, n_terms). For each term column, find the rows
    # where it's nonzero — those are the posts containing the term.
    term_cols = vec.get_feature_names_out()

    out: dict[str, list[dict]] = {term: [] for term in all_terms}
    # Iterate posts once, reading the sparse matrix row by row.
    for i, (_, row) in enumerate(df.iterrows()):
        post_terms = mat[i].nonzero()[1]  # column indices with a hit
        if post_terms.size == 0:
            continue
        post_record = {
            "post_id": row["post_id"],
            "account_id": row["account_id"],
            "platform": row["platform"],
            "text": row["text"],
            "person_spans": (row["person_spans"]
                             if isinstance(row.get("person_spans"), list)
                             else []),
        }
        for col in post_terms:
            out[term_cols[col]].append(post_record)
    return out


# --- CLI: NER model pre-download -------------------------------------------

def _download_ner_model(model_name: str) -> int:
    """Force-online download of the HuggingFace NER model.

    Pops any HF offline env vars BEFORE importing transformers, so a
    leftover ``HF_HUB_OFFLINE=1`` from a previous topics.py run (or from
    the shell) can't sabotage the fetch. Returns a Unix-style exit code
    so the caller can ``sys.exit()`` cleanly.

    :returns: 0 on success, 1 on failure. Failure already logged.
    """
    # Strip offline flags first, before any HF import. transformers /
    # huggingface_hub read these once, at import time, so even setting
    # them back later wouldn't undo the damage.
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if os.environ.pop(key, None) is not None:
            logging.info("Unset %s for the download.", key)

    # Lazy import — same pattern ner.py uses — keeps `python -m colloc`
    # cheap for the non-NER subcommands (we may add some later).
    from ner import _load_pipeline

    logging.info("Downloading NER model %s ...", model_name)
    pipe = _load_pipeline(model_name)
    if pipe is None:
        logging.error("Download failed; see warnings above.")
        return 1
    logging.info("Download OK. Cache at %s",
                 os.environ.get("HF_HOME", "~/.cache/huggingface"))
    return 0


def main() -> None:
    """CLI entry point.

    Currently exposes one subcommand-style option,
    ``--download-ner``, which pre-populates the HuggingFace cache with
    the CamemBERT-NER model in a fresh process. Run before an offline
    pipeline run:

        python -m colloc --download-ner
        python -m colloc --download-ner --ner-model <other-hf-id>

    The collocation functions themselves are imported as ``colloc.xxx``
    from topics.py; there's no CLI to run them standalone yet.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    p = argparse.ArgumentParser(prog="colloc")
    p.add_argument(
        "--download-ner",
        action="store_true",
        help="Pre-download the CamemBERT-NER model into the HuggingFace "
             "cache. Forces online mode for this run regardless of the "
             "ambient HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE env vars.",
    )
    p.add_argument(
        "--ner-model",
        type=str,
        default=DEFAULT_NER_MODEL,
        help=f"HuggingFace model id to download. Default: {DEFAULT_NER_MODEL}.",
    )
    args = p.parse_args()

    if args.download_ner:
        sys.exit(_download_ner_model(args.ner_model))

    # No subcommand picked: show help and exit non-zero, same convention
    # as git/docker. Better than silently doing nothing.
    p.print_help()
    sys.exit(2)


if __name__ == "__main__":
    main()
