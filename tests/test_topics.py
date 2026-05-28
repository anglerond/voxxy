"""
Tests for every function exported by scripts/topics.py.

Tests are grouped into classes by source-file section (embedding,
seed-keyword guidance, topic modeling, output building, main wiring),
so the ``-k`` and ``--collect-only`` flags can target one area at a
time.

Heavy external dependencies are mocked:
    * SentenceTransformer (HF download)
    * BERTopic (model fitting)
    * extract_spans_for_texts (NER pipeline)
    * colloc.* (collocation analysis lives in its own module)

What is NOT mocked:
    * load_seed_groups — pure parsing, run against tmp files
    * apply_seed_boost — pure numpy math
    * topic_records / per_post_records / account_topic_mix
      — pure-Python record shaping on the fake_bertopic_model
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# conftest.py already added scripts/ to sys.path
import topics


# === Embedding ============================================================

class TestEmbed:
    """``embed`` dispatch and the two backends behind it."""

    def test_embed_dispatches_to_minilm(self, synthetic_posts):
        texts = [p["text_clean"] for p in synthetic_posts]
        with patch.object(topics, "embed_minilm") as mock_minilm:
            mock_minilm.return_value = np.zeros((len(texts), 384))
            result = topics.embed(texts, "minilm")
        mock_minilm.assert_called_once_with(texts)
        assert result.shape == (len(texts), 384)

    def test_embed_dispatches_to_tfidf(self, synthetic_posts):
        texts = [p["text_clean"] for p in synthetic_posts]
        result = topics.embed(texts, "tfidf")
        assert result.shape[0] == len(texts)
        assert result.ndim == 2

    def test_embed_unknown_backend_raises(self):
        with pytest.raises(ValueError, match="unknown embedder"):
            topics.embed(["a", "b"], "doesnotexist")

    def test_embed_tfidf_returns_2d_matrix(self, synthetic_posts):
        texts = [p["text_clean"] for p in synthetic_posts]
        result = topics.embed_tfidf(texts)
        assert result.ndim == 2
        assert result.shape[0] == len(texts)
        # SVD output dim is clamped to min(50, n_terms-1, n_texts-1)
        assert result.shape[1] <= 50

    def test_embed_tfidf_clamps_n_components_on_small_corpus(self):
        # 3 docs -> n_components clamped to <= n_docs - 1 = 2
        texts = ["pizza margherita", "pasta carbonara", "risotto champignons"]
        result = topics.embed_tfidf(texts, n_components=50)
        assert result.shape == (3, 2)

    def test_embed_minilm_calls_loader_and_encodes(self, synthetic_posts):
        texts = [p["text_clean"] for p in synthetic_posts]
        fake_model = MagicMock()
        fake_model.encode.return_value = np.zeros((len(texts), 384))
        with patch.object(topics, "_load_sentence_transformer",
                          return_value=fake_model):
            result = topics.embed_minilm(texts)
        fake_model.encode.assert_called_once()
        assert result.shape == (len(texts), 384)

    def test_load_sentence_transformer_raises_systemexit_on_oserror(self):
        """Missing model in HF cache should give a friendly SystemExit."""
        with patch("sentence_transformers.SentenceTransformer",
                   side_effect=OSError("model not found")):
            with pytest.raises(SystemExit) as exc_info:
                topics._load_sentence_transformer()
        msg = str(exc_info.value)
        assert "download.py" in msg
        assert "tfidf" in msg  # the fallback hint


class TestMakeEmbedder:
    """``make_embedder`` returns (corpus_embeddings, embed_new) closures."""

    def test_make_embedder_tfidf_returns_consistent_closure(self, synthetic_posts):
        """The closure must embed new strings into the same space."""
        texts = [p["text_clean"] for p in synthetic_posts]
        corpus_emb, embed_new = topics.make_embedder("tfidf", texts)
        assert corpus_emb.shape[0] == len(texts)

        new_emb = embed_new(["pizza nouveau", "climat urgent"])
        assert new_emb.shape == (2, corpus_emb.shape[1])

    def test_make_embedder_minilm_reuses_same_model(self, synthetic_posts):
        texts = [p["text_clean"] for p in synthetic_posts]
        fake_model = MagicMock()
        fake_model.encode.return_value = np.zeros((len(texts), 384))
        with patch.object(topics, "_load_sentence_transformer",
                          return_value=fake_model):
            corpus_emb, embed_new = topics.make_embedder("minilm", texts)
            embed_new(["seed group keywords"])

        # Same model used for both calls
        assert fake_model.encode.call_count == 2

    def test_make_embedder_unknown_raises(self):
        with pytest.raises(ValueError, match="unknown embedder"):
            topics.make_embedder("nope", ["a", "b"])


# === Seed-keyword guidance ================================================

class TestLoadSeedGroups:
    """Parsing of --seed-keywords and --seed-keywords-file."""

    def test_no_input_returns_empty(self):
        assert topics.load_seed_groups(None, None) == []

    def test_inline_single_group(self):
        groups = topics.load_seed_groups("pizza,pasta,risotto", None)
        assert groups == [["pizza", "pasta", "risotto"]]

    def test_inline_multiple_groups(self):
        groups = topics.load_seed_groups("pizza,pasta;climat,carbone", None)
        assert groups == [["pizza", "pasta"], ["climat", "carbone"]]

    def test_inline_strips_whitespace(self):
        groups = topics.load_seed_groups("  pizza , pasta  ;  climat  ", None)
        assert groups == [["pizza", "pasta"], ["climat"]]

    def test_inline_drops_empty_keywords(self):
        groups = topics.load_seed_groups("pizza,,pasta;", None)
        assert groups == [["pizza", "pasta"]]

    def test_file_input(self, tmp_path):
        path = tmp_path / "seeds.txt"
        path.write_text(
            "# comment line\n"
            "pizza, pasta, risotto\n"
            "\n"  # blank line skipped
            "climat, carbone\n"
            "# another comment\n",
            encoding="utf-8",
        )
        groups = topics.load_seed_groups(None, path)
        assert groups == [
            ["pizza", "pasta", "risotto"],
            ["climat", "carbone"],
        ]

    def test_inline_and_file_combined(self, tmp_path):
        path = tmp_path / "seeds.txt"
        path.write_text("tech, ia, python\n", encoding="utf-8")
        groups = topics.load_seed_groups("pizza,pasta", path)
        # inline first, file second
        assert groups == [["pizza", "pasta"], ["tech", "ia", "python"]]


class TestApplySeedBoost:
    """Numpy math: documents pulled toward nearest seed group."""

    def test_empty_seed_groups_returns_unchanged(self, fake_embeddings):
        out = topics.apply_seed_boost(
            fake_embeddings, [], embed_new=lambda xs: np.zeros((len(xs), 5))
        )
        np.testing.assert_array_equal(out, fake_embeddings)

    def test_boost_preserves_shape(self, fake_embeddings):
        # Use a stub embed_new that places a single seed near food cluster
        def embed_new(strings):
            return np.array([[1.0, 0.0, 0.0, 0.0, 0.0]] * len(strings))

        out = topics.apply_seed_boost(
            fake_embeddings, [["pizza", "pasta"]], embed_new
        )
        assert out.shape == fake_embeddings.shape

    def test_boost_pulls_food_posts_toward_food_seed(self, fake_embeddings):
        """Posts 0-2 are near [1,0,0,0,0]; their cluster centroid should
        shift toward the seed under the default 3:1 blend."""
        def embed_new(strings):
            # one seed group near food cluster
            return np.array([[2.0, 0.0, 0.0, 0.0, 0.0]] * len(strings))

        out = topics.apply_seed_boost(
            fake_embeddings, [["pizza", "pasta"]], embed_new
        )
        # Food posts (0-2) should have moved on the food axis
        food_axis_before = fake_embeddings[:3, 0].mean()
        food_axis_after = out[:3, 0].mean()
        assert food_axis_after > food_axis_before

    def test_boost_weight_controls_blend(self, fake_embeddings):
        def embed_new(strings):
            return np.array([[5.0, 0.0, 0.0, 0.0, 0.0]] * len(strings))

        light = topics.apply_seed_boost(
            fake_embeddings, [["pizza"]], embed_new, weight=(9, 1)
        )
        heavy = topics.apply_seed_boost(
            fake_embeddings, [["pizza"]], embed_new, weight=(1, 9)
        )
        # Heavier seed weight -> bigger shift on the food axis
        assert abs(heavy[0, 0] - fake_embeddings[0, 0]) > \
               abs(light[0, 0] - fake_embeddings[0, 0])

    def test_boost_does_not_mutate_input(self, fake_embeddings):
        original = fake_embeddings.copy()

        def embed_new(strings):
            return np.array([[1.0, 0.0, 0.0, 0.0, 0.0]] * len(strings))

        topics.apply_seed_boost(fake_embeddings, [["pizza"]], embed_new)
        np.testing.assert_array_equal(fake_embeddings, original)


# === Topic modeling =======================================================

class TestFitTopics:
    """fit_topics(): the BERTopic wiring. BERTopic itself is mocked."""

    def test_fit_topics_returns_model_and_assignments(
            self, synthetic_posts, fake_embeddings):
        texts = [p["text_clean"] for p in synthetic_posts]
        fake_assignments = [0, 0, 0, 1, 1, 1, 2, 2, 2]
        fake_model = MagicMock()
        fake_model.fit_transform.return_value = (fake_assignments, None)

        with patch("bertopic.BERTopic", return_value=fake_model):
            model, assignments = topics.fit_topics(
                texts, fake_embeddings, min_topic_size=2
            )
        assert assignments == fake_assignments
        assert model is fake_model
        fake_model.fit_transform.assert_called_once()

    def test_fit_topics_passes_precomputed_embeddings(
            self, synthetic_posts, fake_embeddings):
        texts = [p["text_clean"] for p in synthetic_posts]
        fake_model = MagicMock()
        fake_model.fit_transform.return_value = ([0] * len(texts), None)

        with patch("bertopic.BERTopic", return_value=fake_model):
            topics.fit_topics(texts, fake_embeddings)

        call_kwargs = fake_model.fit_transform.call_args
        passed_embeddings = call_kwargs.kwargs.get("embeddings")
        if passed_embeddings is None and len(call_kwargs.args) >= 2:
            passed_embeddings = call_kwargs.args[1]
        np.testing.assert_array_equal(passed_embeddings, fake_embeddings)


class TestTopicTerms:
    """_topic_terms() shields the caller from BERTopic's return-type mess."""

    def test_topic_terms_normal_topic(self, fake_bertopic_model):
        terms = topics._topic_terms(fake_bertopic_model, 0)
        assert terms == [("pizza", 0.8), ("pasta", 0.6), ("cuisine", 0.4),
                         ("risotto", 0.3), ("recette", 0.2)]

    def test_topic_terms_outlier_returns_empty(self, fake_bertopic_model):
        # BERTopic returns False for tid=-1
        assert topics._topic_terms(fake_bertopic_model, -1) == []

    def test_topic_terms_unknown_id_returns_empty(self, fake_bertopic_model):
        # Our mock returns False for unknown ids
        assert topics._topic_terms(fake_bertopic_model, 999) == []


# === Output building ======================================================

class TestTopicRecords:
    """topic_records(): one dict per discovered topic."""

    def test_topic_records_one_per_topic(self, fake_bertopic_model, posts_df):
        # 9 posts, 3 in each of topics 0, 1, 2; none in outliers in this
        # fixture, but get_topic_info() declares -1 anyway.
        assignments = [0, 0, 0, 1, 1, 1, 2, 2, 2]
        records = topics.topic_records(fake_bertopic_model, posts_df, assignments)
        assert len(records) == 4  # -1, 0, 1, 2
        ids = [r["topic_id"] for r in records]
        assert set(ids) == {-1, 0, 1, 2}

    def test_topic_records_outlier_label(self, fake_bertopic_model, posts_df):
        assignments = [0, 0, 0, 1, 1, 1, 2, 2, 2]
        records = topics.topic_records(fake_bertopic_model, posts_df, assignments)
        outlier = next(r for r in records if r["topic_id"] == -1)
        assert outlier["label"] == "(outliers)"
        assert outlier["top_terms"] == []

    def test_topic_records_label_from_top_three_terms(
            self, fake_bertopic_model, posts_df):
        assignments = [0, 0, 0, 1, 1, 1, 2, 2, 2]
        records = topics.topic_records(fake_bertopic_model, posts_df, assignments)
        food = next(r for r in records if r["topic_id"] == 0)
        assert food["label"] == "pizza / pasta / cuisine"

    def test_topic_records_exemplars_capped_at_three(
            self, fake_bertopic_model, posts_df):
        assignments = [0] * 9  # every post in topic 0
        records = topics.topic_records(fake_bertopic_model, posts_df, assignments)
        topic_0 = next(r for r in records if r["topic_id"] == 0)
        assert len(topic_0["exemplars"]) == 3

    def test_topic_records_top_terms_capped_at_ten(
            self, fake_bertopic_model, posts_df):
        assignments = [0, 0, 0, 1, 1, 1, 2, 2, 2]
        records = topics.topic_records(fake_bertopic_model, posts_df, assignments)
        for r in records:
            assert len(r["top_terms"]) <= 10


class TestPerPostRecords:
    """per_post_records(): flat JSONL-ready stream."""

    def test_per_post_records_length_matches_input(self, posts_df):
        assignments = [0, 0, 0, 1, 1, 1, 2, 2, 2]
        records = topics.per_post_records(posts_df, assignments)
        assert len(records) == len(posts_df)

    def test_per_post_records_required_fields(self, posts_df):
        assignments = [0] * len(posts_df)
        records = topics.per_post_records(posts_df, assignments)
        required = {"post_id", "account_id", "platform",
                    "follower_count", "posted_at", "topic_id"}
        for r in records:
            assert required.issubset(r.keys())

    def test_per_post_records_topic_id_is_int(self, posts_df):
        # numpy int64 must be coerced for JSON safety
        assignments = [np.int64(0)] * len(posts_df)
        records = topics.per_post_records(posts_df, assignments)
        for r in records:
            assert type(r["topic_id"]) is int

    def test_per_post_records_follower_count_is_int(self, posts_df):
        records = topics.per_post_records(posts_df, [0] * len(posts_df))
        for r in records:
            assert type(r["follower_count"]) is int

    def test_per_post_records_preserves_order(self, posts_df):
        assignments = list(range(len(posts_df)))
        records = topics.per_post_records(posts_df, assignments)
        for r, row in zip(records, posts_df.itertuples()):
            assert r["post_id"] == row.post_id


class TestWithTracing:
    """Demonstrates the ``trace`` fixture for inspecting intermediate state.

    Run these with ``pytest -s -v tests/test_topics.py::TestWithTracing``
    to see every intermediate data structure printed to stderr.
    """

    def test_apply_seed_boost_with_tracing(self, fake_embeddings, trace):
        """Inspect every step of the seed-boost transformation."""
        trace("input embeddings", fake_embeddings)

        def embed_new(strings):
            vecs = np.array([[2.0, 0.0, 0.0, 0.0, 0.0]] * len(strings))
            trace("seed embeddings (inside embed_new)", vecs)
            return vecs

        seed_groups = [["pizza", "pasta"]]
        trace("seed groups", seed_groups)

        result = topics.apply_seed_boost(fake_embeddings, seed_groups, embed_new)
        trace("boosted embeddings", result)
        trace("delta (boosted - original)", result - fake_embeddings)

        assert result.shape == fake_embeddings.shape

    def test_account_topic_mix_with_tracing(self, posts_df, trace):
        """Watch the post_topics list aggregate into the mix dict."""
        assignments = [0, 0, 1, 1, 1, 2, 2, 2, -1]
        trace("input dataframe (head)", posts_df)
        trace("topic assignments", assignments)

        records = topics.per_post_records(posts_df, assignments)
        trace("per_post_records output", records)

        mix = topics.account_topic_mix(records)
        trace("account_topic_mix output", mix)

        assert "acct_a" in mix

    def test_topic_records_with_tracing(self, fake_bertopic_model, posts_df,
                                         trace):
        """Walk through topic_records construction."""
        assignments = [0, 0, 0, 1, 1, 1, 2, 2, 2]
        trace("input posts_df shape", posts_df)
        trace("topic assignments", assignments)
        trace("bertopic info table",
              fake_bertopic_model.get_topic_info.return_value)

        records = topics.topic_records(fake_bertopic_model, posts_df,
                                        assignments)
        trace("final records", records)

        assert len(records) == 4


class TestAccountTopicMix:
    """account_topic_mix(): aggregation to {account: {topic: count}}."""

    def test_account_topic_mix_simple(self):
        post_topics = [
            {"account_id": "acct_a", "topic_id": 0},
            {"account_id": "acct_a", "topic_id": 0},
            {"account_id": "acct_a", "topic_id": 1},
            {"account_id": "acct_b", "topic_id": 1},
        ]
        mix = topics.account_topic_mix(post_topics)
        assert mix == {
            "acct_a": {0: 2, 1: 1},
            "acct_b": {1: 1},
        }

    def test_account_topic_mix_empty(self):
        assert topics.account_topic_mix([]) == {}

    def test_account_topic_mix_with_outliers(self):
        post_topics = [
            {"account_id": "acct_a", "topic_id": -1},
            {"account_id": "acct_a", "topic_id": 0},
        ]
        mix = topics.account_topic_mix(post_topics)
        assert mix == {"acct_a": {-1: 1, 0: 1}}

    def test_account_topic_mix_json_serializable(self, posts_df):
        post_topics = topics.per_post_records(posts_df, [0, 1, 2] * 3)
        mix = topics.account_topic_mix(post_topics)
        # Must round-trip through json without error
        json.dumps(mix)


class TestEvaluateAgainstGroundTruth:
    """evaluate_against_ground_truth(): silent on real data, logs on synthetic."""

    def test_no_ground_truth_returns_silently(self, caplog):
        df = pd.DataFrame({"text": ["a", "b"], "post_id": ["1", "2"]})
        topics.evaluate_against_ground_truth(df, [0, 1])
        # No purity log emitted
        assert not any("Purity" in r.message for r in caplog.records)

    def test_perfect_clustering_purity_one(self, posts_df, caplog):
        # Assignments perfectly aligned with _ground_truth_theme groups
        assignments = [0, 0, 0, 1, 1, 1, 2, 2, 2]
        import logging
        with caplog.at_level(logging.INFO):
            topics.evaluate_against_ground_truth(posts_df, assignments)
        purity_logs = [r.message for r in caplog.records if "Purity" in r.message]
        assert len(purity_logs) == 1
        assert "1.000" in purity_logs[0]

    def test_worst_clustering_lower_purity(self, posts_df, caplog):
        # All posts in one topic -> purity = max-class-size / total = 3/9
        assignments = [0] * 9
        import logging
        with caplog.at_level(logging.INFO):
            topics.evaluate_against_ground_truth(posts_df, assignments)
        purity_logs = [r.message for r in caplog.records if "Purity" in r.message]
        assert len(purity_logs) == 1
        assert "0.333" in purity_logs[0]


class TestWriteOutputs:
    """write_outputs(): the all-up disk-write step."""

    def test_write_outputs_creates_expected_files(
            self, tmp_path, fake_bertopic_model, posts_df):
        assignments = [0, 0, 0, 1, 1, 1, 2, 2, 2]

        # colloc is imported by topics as a namespace; patch its 3 funcs.
        with patch.object(topics.colloc, "topic_collocations",
                          return_value={"by_topic": {}}), \
             patch.object(topics.colloc, "term_frequencies",
                          return_value={}), \
             patch.object(topics.colloc, "term_post_index",
                          return_value={}), \
             patch.object(topics, "write_accounts"):
            topics.write_outputs(tmp_path, fake_bertopic_model,
                                 posts_df, assignments)

        expected_files = {
            "topics.json", "post_topics.jsonl", "account_topic_mix.json",
            "topic_collocations.json", "term_frequencies.json",
            "term_posts.json", "topic_barchart.html",
        }
        created = {p.name for p in tmp_path.iterdir()}
        assert expected_files.issubset(created)

    def test_write_outputs_topics_json_is_valid(
            self, tmp_path, fake_bertopic_model, posts_df):
        assignments = [0, 0, 0, 1, 1, 1, 2, 2, 2]
        with patch.object(topics.colloc, "topic_collocations", return_value={}), \
             patch.object(topics.colloc, "term_frequencies", return_value={}), \
             patch.object(topics.colloc, "term_post_index", return_value={}), \
             patch.object(topics, "write_accounts"):
            topics.write_outputs(tmp_path, fake_bertopic_model,
                                 posts_df, assignments)
        data = json.loads((tmp_path / "topics.json").read_text(encoding="utf-8"))
        assert isinstance(data, list)
        assert all("topic_id" in r and "label" in r for r in data)

    def test_write_outputs_post_topics_jsonl_one_per_line(
            self, tmp_path, fake_bertopic_model, posts_df):
        assignments = [0] * len(posts_df)
        with patch.object(topics.colloc, "topic_collocations", return_value={}), \
             patch.object(topics.colloc, "term_frequencies", return_value={}), \
             patch.object(topics.colloc, "term_post_index", return_value={}), \
             patch.object(topics, "write_accounts"):
            topics.write_outputs(tmp_path, fake_bertopic_model,
                                 posts_df, assignments)
        lines = (tmp_path / "post_topics.jsonl").read_text(
            encoding="utf-8").strip().split("\n")
        assert len(lines) == len(posts_df)
        for line in lines:
            json.loads(line)  # each line must parse

    def test_write_outputs_handles_visualization_failure(
            self, tmp_path, fake_bertopic_model, posts_df, caplog):
        """A failure in visualize_barchart should warn, not crash."""
        fake_bertopic_model.visualize_barchart.side_effect = RuntimeError("boom")
        assignments = [0] * len(posts_df)
        with patch.object(topics.colloc, "topic_collocations", return_value={}), \
             patch.object(topics.colloc, "term_frequencies", return_value={}), \
             patch.object(topics.colloc, "term_post_index", return_value={}), \
             patch.object(topics, "write_accounts"):
            topics.write_outputs(tmp_path, fake_bertopic_model,
                                 posts_df, assignments)
        assert any("Visualization skipped" in r.message for r in caplog.records)


# === Main wiring ==========================================================

class TestMain:
    """Smoke tests for main(): does it wire the pieces together correctly."""

    def test_main_raises_systemexit_on_missing_input(self, tmp_path, monkeypatch):
        args = MagicMock()
        args.input = tmp_path / "nonexistent.jsonl"
        args.outdir = tmp_path / "out"
        args.local_only = False

        monkeypatch.setattr(topics, "build_parser",
                            lambda *_a, **_kw: MagicMock(
                                parse_args=lambda: args))
        monkeypatch.setattr(topics, "log_args", lambda *_a, **_kw: None)
        monkeypatch.setattr(topics, "configure_hf_env", lambda *_a, **_kw: None)
        monkeypatch.setattr(topics, "log_hf_env", lambda *_a, **_kw: None)

        with pytest.raises(SystemExit, match="Input file not found"):
            topics.main()

    def test_main_end_to_end_with_tfidf_backend(
            self, tmp_path, synthetic_jsonl, posts_df, monkeypatch):
        """Wires the pipeline with tfidf + mocked BERTopic + mocked colloc."""
        outdir = tmp_path / "out"
        args = MagicMock()
        args.input = synthetic_jsonl
        args.outdir = outdir
        args.local_only = False
        args.ner = False
        args.ner_model = "Jean-Baptiste/camembert-ner"
        args.seed_keywords = None
        args.seed_keywords_file = None
        args.embedder = "tfidf"
        args.min_topic_size = 2

        monkeypatch.setattr(topics, "build_parser",
                            lambda *_a, **_kw: MagicMock(
                                parse_args=lambda: args))
        monkeypatch.setattr(topics, "log_args", lambda *_a, **_kw: None)
        monkeypatch.setattr(topics, "configure_hf_env", lambda *_a, **_kw: None)
        monkeypatch.setattr(topics, "log_hf_env", lambda *_a, **_kw: None)
        monkeypatch.setattr(topics, "load_posts", lambda _p: posts_df)
        monkeypatch.setattr(topics, "write_accounts", lambda *_a, **_kw: None)

        fake_model = MagicMock()
        fake_model.get_topic_info.return_value = pd.DataFrame({
            "Topic": [-1, 0], "Count": [0, len(posts_df)],
            "Name": ["-1_outliers", "0_general"],
        })
        fake_model.get_topic.side_effect = lambda tid: (
            [("term", 0.5)] if tid != -1 else False
        )
        fake_model.fit_transform.return_value = (
            [0] * len(posts_df), None
        )
        fake_fig = MagicMock()
        fake_model.visualize_barchart.return_value = fake_fig

        monkeypatch.setattr("bertopic.BERTopic",
                            lambda *_a, **_kw: fake_model)
        monkeypatch.setattr(topics.colloc, "topic_collocations",
                            lambda *_a, **_kw: {})
        monkeypatch.setattr(topics.colloc, "term_frequencies",
                            lambda *_a, **_kw: {})
        monkeypatch.setattr(topics.colloc, "term_post_index",
                            lambda *_a, **_kw: {})

        topics.main()

        assert (outdir / "topics.json").exists()
        assert (outdir / "post_topics.jsonl").exists()
        assert (outdir / "account_topic_mix.json").exists()

    def test_main_uses_mention_regex_when_ner_disabled(
            self, synthetic_jsonl, posts_df, tmp_path, monkeypatch):
        """With --ner off, @-mentions must still be extracted by regex."""
        captured: dict = {}

        def capture_df(df, model, topics_list):
            captured["person_spans"] = df["person_spans"].tolist()
            return []

        outdir = tmp_path / "out"
        args = MagicMock()
        args.input = synthetic_jsonl
        args.outdir = outdir
        args.local_only = False
        args.ner = False
        args.seed_keywords = None
        args.seed_keywords_file = None
        args.embedder = "tfidf"
        args.min_topic_size = 2

        monkeypatch.setattr(topics, "build_parser",
                            lambda *_a, **_kw: MagicMock(
                                parse_args=lambda: args))
        monkeypatch.setattr(topics, "log_args", lambda *_a, **_kw: None)
        monkeypatch.setattr(topics, "configure_hf_env", lambda *_a, **_kw: None)
        monkeypatch.setattr(topics, "log_hf_env", lambda *_a, **_kw: None)
        monkeypatch.setattr(topics, "load_posts", lambda _p: posts_df)
        monkeypatch.setattr(topics, "fit_topics",
                            lambda *_a, **_kw: (MagicMock(), [0] * len(posts_df)))
        monkeypatch.setattr(topics, "write_outputs", capture_df)
        monkeypatch.setattr(topics, "evaluate_against_ground_truth",
                            lambda *_a, **_kw: None)

        topics.main()

        # Post p001 contains "@chef_paolo" -> exactly one mention span
        spans_p001 = captured["person_spans"][0]
        assert len(spans_p001) == 1
        assert spans_p001[0]["kind"] == "mention"
        assert spans_p001[0]["text"] == "@chef_paolo"
