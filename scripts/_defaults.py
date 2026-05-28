"""Default values for the analysis pipeline CLIs.

One dict per stage. Keys match the argparse ``dest`` names used by the
corresponding script's ``build_parser`` (long flag with dashes converted
to underscores: ``--cache-dir`` → ``cache_dir``).

Every flag is listed explicitly — including those whose default is
``None`` or ``False`` — so this file is the single source of truth for
what the pipeline accepts and what it does by default.
"""

from pathlib import Path
from typing import Any


STAGE1_DEFAULTS: dict[str, Any] = {
    # I/O
    "input":              Path("data/01-normalize/synthetic_posts.jsonl"),
    "outdir":             Path("data/02-enrich"),
    # Topic model
    "embedder":           "minilm",  # "tfidf" or "minilm"
    "min_topic_size":     8,
    # HuggingFace cache / offline mode
    "cache_dir":          "~\.cache\huggingface",
    "local_only":         True,
    "download_only":      False,
    # Seeded topic modelling
    "seed_keywords":      None,  # comma-separated list of keywords, grouped by semicolon, e.g. "cat,dog;apple,banana"
    "seed_keywords_file": None,
    # NER defaults
    "ner_model":          "Jean-Baptiste/camembert-ner",
    "ner":                True,  # whether to run NER at all; if False, --ner-model is ignored
}

STAGE2_DEFAULTS: dict[str, Any] = {
    "input":             Path("data/01-normalize/synthetic_posts.jsonl"),
    "outdir":            Path("data/02-enrich"),
    "top_k_per_account": 10,
    "expand":            False,
    "user_keywords":     None,  # comma-separated list of keywords, grouped by semicolon, e.g. "cat,dog;apple,banana"
    "n_neighbors":       5,
    "cache_dir":         "./models",
    "local_only":        True,
    "download_only":     False
}

STAGE3A_DEFAULTS: dict[str, Any] = {
    "input":        Path("data/01-normalize/synthetic_posts.jsonl"),
    "spread":       Path("data/02-enrich/keyword_spread.json"),
    "output":       Path("data/03-visualize/spread_timeline.html"),
    "min_accounts": 2,
    "top_n":        12,
    "keywords":     None,
}