"""Text preprocessing with NLTK: cleaning, tokenizing, stopword removal, stemming.

Only NLTK components that need no large data downloads are used (Treebank tokenizer,
Snowball stemmer). The small stopwords corpus is downloaded on first run; if that is
not possible a built-in stopword list is used instead.
"""
from __future__ import annotations

import re
from functools import lru_cache

import nltk
from nltk.stem.snowball import SnowballStemmer
from nltk.tokenize import TreebankWordTokenizer

_FALLBACK_STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "you", "your", "yours", "he", "him", "his",
    "she", "her", "it", "its", "they", "them", "their", "this", "that", "these", "those", "am",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "a", "an", "the", "and", "but", "if", "or", "because", "as", "until", "while", "of", "at",
    "by", "for", "with", "about", "to", "from", "in", "on", "up", "out", "then", "so", "than",
    "too", "very", "s", "t", "will", "just", "should", "now", "there", "here", "all", "any",
    "some", "such", "only", "own", "same", "into", "over", "again", "further", "once", "both",
    "each", "few", "more", "most", "other", "who", "whom", "would", "could", "u", "ur", "pls",
    "please", "want", "need", "like", "get", "got",
}


def _load_stopwords() -> set[str]:
    try:
        from nltk.corpus import stopwords
        try:
            words = set(stopwords.words("english"))
        except LookupError:
            nltk.download("stopwords", quiet=True)
            words = set(stopwords.words("english"))
        # A few chat-specific filler words on top of NLTK's list.
        return words | {"u", "ur", "pls", "please", "want", "need", "like", "get", "got", "would", "could"}
    except Exception:
        return set(_FALLBACK_STOPWORDS)


# Words that carry meaning in FAQ questions and must NOT be treated as stopwords.
# Question words (how/what/where...) stay stopwords: they appear in every FAQ and add noise.
_KEEP = {"not", "no", "nor", "free", "off", "without"}
STOPWORDS = _load_stopwords() - _KEEP

_tokenizer = TreebankWordTokenizer()
_stemmer = SnowballStemmer("english")

# Light domain synonym normalisation so different wording maps to the same term.
_SYNONYMS_RAW = {
    "parcel": "package", "shipment": "package",
    "delivery": "shipping", "deliver": "ship", "postage": "shipping",
    "purchase": "order", "buy": "order",
    "coupon": "promo", "voucher": "promo", "discount": "promo",
    "login": "log", "signin": "sign",
    "money": "refund", "reimbursement": "refund",
    "broken": "damaged", "abroad": "international", "overseas": "international",
    "cost": "price", "fee": "price", "charge": "price",
    "pwd": "password", "pasword": "password",
}
SYNONYMS = {_stemmer.stem(k): _stemmer.stem(v) for k, v in _SYNONYMS_RAW.items()}

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\S+@\S+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_SPACES_RE = re.compile(r"\s+")
# Contractions typed without an apostrophe ("doesnt", "cant") -> "<word> not".
_NO_APOSTROPHE_RE = re.compile(r"\b(do|does|did|is|are|was|were|has|have|could|would|should|ca|wo)nt\b")


def clean_text(text: str) -> str:
    """Lowercase, expand n't, strip URLs/emails/punctuation and collapse whitespace."""
    text = text.lower().replace("’", "'")
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = text.replace("n't", " not").replace("'", " ")
    text = _NON_ALNUM_RE.sub(" ", text)
    text = _NO_APOSTROPHE_RE.sub(r"\1 not", text)
    return _SPACES_RE.sub(" ", text).strip()


def tokenize(text: str) -> list[str]:
    return _tokenizer.tokenize(clean_text(text))


@lru_cache(maxsize=4096)
def preprocess(text: str) -> tuple[str, ...]:
    """Full pipeline: clean -> tokenize -> drop stopwords -> stem -> synonym-normalise."""
    result = []
    for token in tokenize(text):
        if token in STOPWORDS:
            continue
        stem = _stemmer.stem(token)
        result.append(SYNONYMS.get(stem, stem))
    return tuple(result)


def preprocess_to_string(text: str) -> str:
    return " ".join(preprocess(text))
