"""Text preprocessing with NLTK: cleaning, tokenizing, stopword removal, stemming.

Only NLTK components that need no data downloads are used (Treebank tokenizer, Snowball
stemmer). NLTK's English stopwords list is bundled in ``stopwords_en.txt`` so the app works
offline and on read-only/serverless hosts such as Vercel.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from nltk.stem.snowball import SnowballStemmer
from nltk.tokenize import TreebankWordTokenizer

_STOPWORDS_FILE = Path(__file__).with_name("stopwords_en.txt")
# A few chat-specific filler words on top of NLTK's list.
_EXTRA_STOPWORDS = {"u", "ur", "pls", "please", "want", "need", "like", "get", "got", "would", "could"}


def _load_stopwords() -> set[str]:
    lines = _STOPWORDS_FILE.read_text(encoding="utf-8").splitlines()
    words = {w.strip() for w in lines if w.strip() and not w.startswith("#")}
    return words | _EXTRA_STOPWORDS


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
