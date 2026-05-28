"""
Pre-download HuggingFace models used by the brand-monitoring pipeline.

Consolidates what used to live in two places:

    topics.py    --download-only        (sentence-transformer embedder)
    colloc.py    --download-ner         (CamemBERT-NER tagger)

into one CLI so cache population is no longer a side effect of the
analysis scripts. ``topics.py`` and ``colloc.py`` now run analysis only;
if a required model is missing from the cache they emit a warning that
points the user at this script.

Both downloads target the default HuggingFace cache location
(``~/.cache/huggingface``) — this script does NOT take a ``--cache-dir``
flag. If the caller wants a non-default location, they should set
``HF_HOME`` in the environment before running; transformers and
sentence-transformers will pick it up.

Each model is loaded in this same process. Before any HF import we pop
``HF_HUB_OFFLINE`` and ``TRANSFORMERS_OFFLINE`` from the environment so
a leftover offline flag from a previous run can't sabotage the fetch
(transformers / huggingface_hub read those vars once, at import time).

Usage::

    python download.py                 # download both (default)
    python download.py --all           # same
    python download.py --embed         # embedder only
    python download.py --ner           # NER only
    python download.py --embed-model <hf-id>   # override embedder id
    python download.py --ner-model   <hf-id>   # override NER id

Exit code is 0 if every requested download succeeded, 1 otherwise.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

# Default model ids. Imported from _french / colloc so we have a single
# source of truth and overriding the embedder model in _french
# automatically propagates here.
from _french import FRENCH_EMBED_MODEL
from colloc import DEFAULT_NER_MODEL


def _clear_offline_flags() -> None:
    """Strip any HF offline env vars before transformers gets imported.

    transformers and huggingface_hub read ``HF_HUB_OFFLINE`` /
    ``TRANSFORMERS_OFFLINE`` once, at module-import time, so unsetting
    them later has no effect on an already-loaded process. This must run
    *before* the first HF import in this process.
    """
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if os.environ.pop(key, None) is not None:
            logging.info("Unset %s for the download.", key)


def download_embedder(model_name: str) -> bool:
    """Pre-populate the HF cache with the sentence-transformer embedder.

    Loads the model via ``SentenceTransformer(model_name)``, which is
    the same call ``topics.py`` makes at analysis time. The load
    triggers a download into the default HF cache if the model is not
    already present.

    :param model_name: HuggingFace model id (e.g.
                       ``sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2``).
    :returns: ``True`` on success, ``False`` if loading failed. Failure
              is logged at WARNING level.
    """
    logging.info("Downloading embedder %s ...", model_name)
    try:
        from sentence_transformers import SentenceTransformer
        SentenceTransformer(model_name)
    except Exception as e:  # network, HF errors, missing deps, ...
        logging.warning("Embedder download failed: %s", e)
        return False
    logging.info("Embedder OK.")
    return True


def download_ner(model_name: str) -> bool:
    """Pre-populate the HF cache with the CamemBERT-NER tagger.

    Delegates to ``ner._load_pipeline``, which is the same helper the
    pipeline uses at analysis time, so a successful download here
    guarantees the analysis path will also find the model.

    :param model_name: HuggingFace model id (e.g.
                       ``Jean-Baptiste/camembert-ner``).
    :returns: ``True`` on success, ``False`` if loading failed.
    """
    logging.info("Downloading NER model %s ...", model_name)
    try:
        from ner import _load_pipeline
        pipe = _load_pipeline(model_name)
    except Exception as e:
        logging.warning("NER download failed: %s", e)
        return False
    if pipe is None:
        # _load_pipeline already logged the underlying warning.
        logging.warning("NER download failed; see warnings above.")
        return False
    logging.info("NER OK.")
    return True


def main() -> None:
    """CLI entry point.

    Downloads the embedder, the NER model, or both into the default
    HuggingFace cache. Exits 0 if every requested download succeeded,
    1 otherwise.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    p = argparse.ArgumentParser(
        prog="download",
        description="Pre-download HuggingFace models for the pipeline. "
                    "Targets the default HF cache (~/.cache/huggingface) "
                    "unless HF_HOME is set in the environment.",
    )
    # Three selectors. --all is the default when nothing is passed, so
    # the bare `python download.py` does the obvious thing.
    p.add_argument("--all", action="store_true",
                   help="Download both embedder and NER (default).")
    p.add_argument("--embed", action="store_true",
                   help="Download the sentence-transformer embedder only.")
    p.add_argument("--ner", action="store_true",
                   help="Download the CamemBERT-NER model only.")
    p.add_argument("--embed-model", type=str, default=FRENCH_EMBED_MODEL,
                   help=f"Embedder HF id. Default: {FRENCH_EMBED_MODEL}.")
    p.add_argument("--ner-model", type=str, default=DEFAULT_NER_MODEL,
                   help=f"NER HF id. Default: {DEFAULT_NER_MODEL}.")
    args = p.parse_args()

    # If no selector is passed (or --all is), do both. If the user
    # passed --embed and --ner explicitly, that's also "both"; treat it
    # the same way.
    want_embed = args.all or args.embed or not (args.embed or args.ner)
    want_ner = args.all or args.ner or not (args.embed or args.ner)

    _clear_offline_flags()

    ok = True
    if want_embed:
        ok &= download_embedder(args.embed_model)
    if want_ner:
        ok &= download_ner(args.ner_model)

    logging.info("Cache at %s",
                 os.environ.get("HF_HOME", "~/.cache/huggingface"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
