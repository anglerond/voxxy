"""
Shared pytest fixtures for the topics.py test suite.

Provides:
    * ``synthetic_posts``  — small in-memory dataset matching the schema
                             of data/01-normalize/synthetic_posts.jsonl
    * ``synthetic_jsonl``  — same data written to a tmp .jsonl file
    * ``posts_df``         — DataFrame as load_posts would return it
    * ``fake_embeddings``  — deterministic dummy embedding matrix
    * ``fake_bertopic``    — a stand-in BERTopic-shaped object for tests
                             that don't need a real fit
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest


# --- Path setup ------------------------------------------------------------
# Tests live in <repo>/tests/ and topics.py lives in <repo>/scripts/.
# Add scripts/ to sys.path so `import topics` works from anywhere.

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


# --- Synthetic data --------------------------------------------------------
# Three accounts × 4 posts spanning three themes (food, climate, tech).
# Schema matches data/01-normalize/synthetic_posts.jsonl as consumed by
# load_posts().

SYNTHETIC_POSTS: list[dict] = [
    # --- food theme, account A (instagram) ---
    {
        "post_id": "p001", "account_id": "acct_a", "platform": "instagram",
        "follower_count": 12000, "posted_at": "2025-01-10T09:00:00Z",
        "text": "Notre nouvelle pizza margherita arrive ! @chef_paolo #pizza #food",
        "text_clean": "nouvelle pizza margherita arrive chef pizza food",
        "_ground_truth_theme": "food",
    },
    {
        "post_id": "p002", "account_id": "acct_a", "platform": "instagram",
        "follower_count": 12000, "posted_at": "2025-01-11T10:00:00Z",
        "text": "Recette pasta carbonara authentique italienne",
        "text_clean": "recette pasta carbonara authentique italienne",
        "_ground_truth_theme": "food",
    },
    {
        "post_id": "p003", "account_id": "acct_a", "platform": "instagram",
        "follower_count": 12000, "posted_at": "2025-01-12T11:00:00Z",
        "text": "Risotto aux champignons, un classique de la cuisine",
        "text_clean": "risotto champignons classique cuisine",
        "_ground_truth_theme": "food",
    },
    # --- climate theme, account B (tiktok) ---
    {
        "post_id": "p004", "account_id": "acct_b", "platform": "tiktok",
        "follower_count": 50000, "posted_at": "2025-01-10T14:00:00Z",
        "text": "Le rechauffement climatique s'accelere #climat #environnement",
        "text_clean": "rechauffement climatique accelere climat environnement",
        "_ground_truth_theme": "climate",
    },
    {
        "post_id": "p005", "account_id": "acct_b", "platform": "tiktok",
        "follower_count": 50000, "posted_at": "2025-01-11T15:00:00Z",
        "text": "Comment reduire son empreinte carbone au quotidien",
        "text_clean": "reduire empreinte carbone quotidien",
        "_ground_truth_theme": "climate",
    },
    {
        "post_id": "p006", "account_id": "acct_b", "platform": "tiktok",
        "follower_count": 50000, "posted_at": "2025-01-12T16:00:00Z",
        "text": "Energies renouvelables : solaire et eolien expliques @prof_marie",
        "text_clean": "energies renouvelables solaire eolien expliques",
        "_ground_truth_theme": "climate",
    },
    # --- tech theme, account C (tiktok) ---
    {
        "post_id": "p007", "account_id": "acct_c", "platform": "tiktok",
        "follower_count": 8000, "posted_at": "2025-01-10T20:00:00Z",
        "text": "Nouvelle intelligence artificielle revolutionnaire #IA #tech",
        "text_clean": "nouvelle intelligence artificielle revolutionnaire tech",
        "_ground_truth_theme": "tech",
    },
    {
        "post_id": "p008", "account_id": "acct_c", "platform": "tiktok",
        "follower_count": 8000, "posted_at": "2025-01-11T21:00:00Z",
        "text": "Programmation python pour debutants tutorial",
        "text_clean": "programmation python debutants tutorial",
        "_ground_truth_theme": "tech",
    },
    {
        "post_id": "p009", "account_id": "acct_c", "platform": "tiktok",
        "follower_count": 8000, "posted_at": "2025-01-12T22:00:00Z",
        "text": "Machine learning et deep learning expliques simplement",
        "text_clean": "machine learning deep learning expliques simplement",
        "_ground_truth_theme": "tech",
    },
]


@pytest.fixture
def synthetic_posts() -> list[dict]:
    """Return a fresh copy of the in-memory synthetic dataset."""
    return [dict(p) for p in SYNTHETIC_POSTS]


@pytest.fixture
def synthetic_jsonl(tmp_path: Path, synthetic_posts: list[dict]) -> Path:
    """Write the synthetic posts to a temp .jsonl file, return its path."""
    path = tmp_path / "synthetic_posts.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for post in synthetic_posts:
            f.write(json.dumps(post, ensure_ascii=False) + "\n")
    return path


@pytest.fixture
def posts_df(synthetic_posts: list[dict]) -> pd.DataFrame:
    """DataFrame in the shape that load_posts() produces."""
    return pd.DataFrame(synthetic_posts)


@pytest.fixture
def fake_embeddings(synthetic_posts: list[dict]) -> np.ndarray:
    """Deterministic 3-cluster embedding matrix aligned with synthetic_posts.

    Posts 0-2 (food)   -> cluster around [1, 0, 0]
    Posts 3-5 (climate)-> cluster around [0, 1, 0]
    Posts 6-8 (tech)   -> cluster around [0, 0, 1]

    Lets us drive seed-boost / cosine-similarity logic with predictable
    nearest-neighbour outcomes without invoking a real model.
    """
    rng = np.random.default_rng(seed=42)
    centroids = {
        "food":    np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
        "climate": np.array([0.0, 1.0, 0.0, 0.0, 0.0]),
        "tech":    np.array([0.0, 0.0, 1.0, 0.0, 0.0]),
    }
    vectors = []
    for post in synthetic_posts:
        c = centroids[post["_ground_truth_theme"]]
        noise = rng.normal(0, 0.01, size=5)
        vectors.append(c + noise)
    return np.array(vectors)


@pytest.fixture
def trace(request):
    """Pretty-print intermediate data structures during a test.

    Usage in a test:

        def test_foo(trace, posts_df):
            trace("input", posts_df)
            result = topics.per_post_records(posts_df, [0]*9)
            trace("result", result)
            assert len(result) == 9

    Output is suppressed unless you run pytest with ``-s`` (so it
    doesn't pollute normal CI runs). Numpy arrays show shape + dtype +
    a preview; pandas DataFrames show head() + shape; dicts/lists are
    pretty-printed with json/pprint.
    """
    import pprint
    import sys

    test_name = request.node.name
    counter = {"n": 0}

    def _trace(label: str, value) -> None:
        counter["n"] += 1
        step = counter["n"]
        header = f"\n[{test_name}] step {step}: {label}"
        sep = "-" * len(header.strip())
        print(header, file=sys.stderr)
        print(f"  type: {type(value).__name__}", file=sys.stderr)

        if isinstance(value, np.ndarray):
            print(f"  shape: {value.shape}", file=sys.stderr)
            print(f"  dtype: {value.dtype}", file=sys.stderr)
            preview = np.array2string(value, max_line_width=80, threshold=20,
                                       precision=4, suppress_small=True)
            print(f"  value:\n{preview}", file=sys.stderr)
        elif isinstance(value, pd.DataFrame):
            print(f"  shape: {value.shape}", file=sys.stderr)
            print(f"  columns: {list(value.columns)}", file=sys.stderr)
            print(f"  head:\n{value.head().to_string()}", file=sys.stderr)
        elif isinstance(value, (dict, list)):
            try:
                preview = json.dumps(value, indent=2, ensure_ascii=False,
                                     default=str)
                if len(preview) > 2000:
                    preview = preview[:2000] + f"\n  ... ({len(preview)} chars total)"
                print(f"  value:\n{preview}", file=sys.stderr)
            except (TypeError, ValueError):
                print(f"  value:\n{pprint.pformat(value, width=80)}",
                      file=sys.stderr)
        else:
            print(f"  value: {value!r}", file=sys.stderr)
        print(sep, file=sys.stderr)

    return _trace


@pytest.fixture
def fake_bertopic_model():
    """Stand-in for a fitted BERTopic model with the methods topics.py uses.

    Mocks get_topic_info() and get_topic() to return shapes matching the
    real BERTopic API, so topic_records / _topic_terms can be tested
    without fitting an actual model.
    """
    model = MagicMock()
    info_df = pd.DataFrame({
        "Topic": [-1, 0, 1, 2],
        "Count": [0, 3, 3, 3],
        "Name": ["-1_outliers", "0_pizza_pasta", "1_climat_carbone", "2_ia_python"],
    })
    model.get_topic_info.return_value = info_df

    topic_terms = {
        -1: False,  # BERTopic returns False for outliers
        0: [("pizza", 0.8), ("pasta", 0.6), ("cuisine", 0.4),
            ("risotto", 0.3), ("recette", 0.2)],
        1: [("climat", 0.9), ("carbone", 0.7), ("renouvelable", 0.5),
            ("environnement", 0.4), ("solaire", 0.3)],
        2: [("ia", 0.8), ("python", 0.7), ("learning", 0.6),
            ("intelligence", 0.5), ("programmation", 0.4)],
    }
    model.get_topic.side_effect = lambda tid: topic_terms.get(tid, False)

    fig = MagicMock()
    fig.write_html = MagicMock()
    model.visualize_barchart.return_value = fig

    return model
