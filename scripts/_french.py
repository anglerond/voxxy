"""
French text-processing configuration, shared between the analysis scripts.

Vendored here so the pipeline has no soft dependency on spaCy or NLTK.
Both analyzer scripts (analyze_topics.py, extract_keywords.py) import
FRENCH_STOPWORDS and FRENCH_TOKEN_PATTERN to keep their CountVectorizer
behaviour consistent.

If we ever need a second language, replace this module with a small
factory keyed on detected language; the call sites won't have to change
shape.
"""
from __future__ import annotations


# French stopwords, split into two transparent blocks.
#
# NLTK_FRENCH_STOPWORDS is the Snowball French stopword list as shipped by
# NLTK (nltk.corpus.stopwords.words('french')) — 157 words, vendored here
# verbatim so the pipeline doesn't need nltk.download('stopwords') at runtime
# or an outbound network on first install. Public domain (Snowball project).
#
# EXTRA_FRENCH_STOPWORDS adds the multi-letter remainders of contractions
# that our token_pattern preserves (lorsqu', jusqu', …) and common adverbs /
# prepositions / quantifiers that NLTK omits but that carry no topical
# signal in caption-length social posts (très, déjà, parfois, …).
#
# To use just the NLTK list, set FRENCH_STOPWORDS = NLTK_FRENCH_STOPWORDS.
# To extend, append to EXTRA_FRENCH_STOPWORDS; keep NLTK_FRENCH_STOPWORDS
# untouched so it stays a faithful copy.

NLTK_FRENCH_STOPWORDS: list[str] = [
    # Pronouns, articles, determiners, possessives, basic prepositions
    "au", "aux", "avec", "ce", "ces", "dans", "de", "des", "du",
    "elle", "en", "et", "eux", "il", "ils",
    "je", "la", "le", "les", "leur", "lui",
    "ma", "mais", "me", "même", "mes", "moi", "mon",
    "ne", "nos", "notre", "nous",
    "on", "ou", "par", "pas", "pour", "qu", "que", "qui",
    "sa", "se", "ses", "son", "sur",
    "ta", "te", "tes", "toi", "ton", "tu",
    "un", "une", "vos", "votre", "vous",
    # Single-letter remainders of contractions (filtered by the 2+ length
    # token_pattern anyway, kept here for fidelity to NLTK's list)
    "c", "d", "j", "l", "à", "m", "n", "s", "t", "y",
    # Être — conjugations across tenses/modes
    "été", "étée", "étées", "étés",
    "étant", "étante", "étants", "étantes",
    "suis", "es", "est", "sommes", "êtes", "sont",
    "serai", "seras", "sera", "serons", "serez", "seront",
    "serais", "serait", "serions", "seriez", "seraient",
    "étais", "était", "étions", "étiez", "étaient",
    "fus", "fut", "fûmes", "fûtes", "furent",
    "sois", "soit", "soyons", "soyez", "soient",
    "fusse", "fusses", "fût", "fussions", "fussiez", "fussent",
    # Avoir — conjugations across tenses/modes
    "ayant", "ayante", "ayantes", "ayants",
    "eu", "eue", "eues", "eus",
    "ai", "as", "avons", "avez", "ont",
    "aurai", "auras", "aura", "aurons", "aurez", "auront",
    "aurais", "aurait", "aurions", "auriez", "auraient",
    "avais", "avait", "avions", "aviez", "avaient",
    "eut", "eûmes", "eûtes", "eurent",
    "aie", "aies", "ait", "ayons", "ayez", "aient",
    "eusse", "eusses", "eût", "eussions", "eussiez", "eussent",
]

EXTRA_FRENCH_STOPWORDS: list[str] = [
    # Multi-letter remainders of contractions (token_pattern strips the
    # apostrophe; pieces ≥ 2 letters survive and need to be filtered here.
    # NLTK already has 'qu'; we add the longer cousins.)
    "lorsqu", "puisqu", "quoiqu", "jusqu",
    # Common adverbs / quantifiers / connectives that NLTK omits
    "très", "trop", "bien", "peu", "beaucoup", "aussi", "encore",
    "déjà", "toujours", "souvent", "parfois", "ici", "là",
    "comme", "comment", "pourquoi", "quand",
    "ainsi", "alors", "puis", "ensuite", "enfin",
    "tout", "tous", "toute", "toutes",
    "chaque", "plusieurs", "quelques", "certains", "certaines",
    "autre", "autres", "mêmes",
    "rien", "personne", "jamais", "non", "oui",
    "aucun", "aucune", "plus",
    # Demonstrative / relative completions
    "celui", "celle", "ceux", "celles", "cela", "ça", "cet", "cette",
    "dont", "où", "quoi",
    # Prepositions NLTK omits
    "sans", "vers", "chez", "entre", "depuis", "pendant",
    "avant", "après", "contre", "selon", "via", "hors",
    # A few negations / conjunctions
    "donc", "or", "ni", "car", "si", "soi",
    # Possessives NLTK omits
    "leurs", "elles",
]

FRENCH_STOPWORDS: list[str] = NLTK_FRENCH_STOPWORDS + EXTRA_FRENCH_STOPWORDS


# Match runs of 2+ Unicode letters.
#   (?u)         — switch on Unicode-aware matching
#   \b           — word boundary
#   [^\W\d_]{2,} — 2+ chars that are word chars but not digits/underscore;
#                  this catches accented letters (durabilité, café,
#                  étirements) that an [a-zA-Z] class would silently drop
#
# Single-letter pieces from contractions (d', l', j', n', c', s', t', m')
# are dropped by the length floor and don't need to be in the stopwords.
FRENCH_TOKEN_PATTERN: str = r"(?u)\b[^\W\d_]{2,}\b"


# French-specific embedding model. XLM-RoBERTa-based, 768-dim output,
# ~450MB on disk. Identified in the MTEB-French benchmark (Ciancone et al.,
# 2024) as a strong French-specific performer. MIT-licensed. Drop-in via
# the sentence-transformers API.
#
# Note: the model card recommends a "query : " prefix for asymmetric
# retrieval. Our pipeline is symmetric (post-to-post, term-to-term), so
# no prefix is applied.
FRENCH_EMBED_MODEL: str = "OrdalieTech/Solon-embeddings-base-0.1"
DEFAULT_NER_MODEL: str = "Jean-Baptiste/camembert-ner"


# Shared config for the c-TF-IDF labelling vectorizer (CountVectorizer
# inside BERTopic) and the TF-IDF fallback embedder. Kept in one place
# so the two stay consistent: same tokenization rules, same stopwords,
# same n-gram range.
FRENCH_VEC_KWARGS = dict(
    ngram_range=(1, 2),
    min_df=2,
    stop_words=FRENCH_STOPWORDS,
    token_pattern=FRENCH_TOKEN_PATTERN,
)