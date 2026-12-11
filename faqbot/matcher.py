"""FAQ matching using TF-IDF vectors and cosine similarity, plus simple small-talk intents."""
from __future__ import annotations

import json
import random
import re
from difflib import get_close_matches
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .preprocess import clean_text, preprocess, preprocess_to_string

DEFAULT_FAQ_PATH = Path(__file__).resolve().parent.parent / "data" / "faqs.json"

# Small-talk intents handled before FAQ matching (pattern -> possible replies).
SMALL_TALK = [
    (re.compile(r"^(hi|hello|hey|hiya|good (morning|afternoon|evening)|greetings)\b"),
     ["Hello! 👋 Ask me anything about orders, shipping, returns, payments or your account.",
      "Hi there! How can I help you today?"]),
    (re.compile(r"\b(thanks|thank you|thx|cheers|appreciate it)\b"),
     ["You're welcome! Anything else I can help with?", "Happy to help! 😊"]),
    (re.compile(r"^(bye|goodbye|see you|see ya|that s all|thats all)\b"),
     ["Goodbye! Have a great day. 👋", "Bye! Come back any time."]),
    (re.compile(r"\b(who|what) are you\b|\byour name\b|\bare you a (bot|robot|human)\b"),
     ["I'm the yeneRedat FAQ assistant, a bot that finds answers from our help centre."]),
]


@dataclass
class MatchResult:
    answer: str
    matched_question: str | None = None
    category: str | None = None
    score: float = 0.0
    intent: str = "faq"  # faq | small_talk | fallback | empty
    suggestions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "matched_question": self.matched_question,
            "category": self.category,
            "score": round(self.score, 3),
            "intent": self.intent,
            "suggestions": self.suggestions,
        }


class FAQMatcher:
    """Finds the FAQ most similar to a user question.

    Two TF-IDF models are combined:
      * word level  - on NLTK-preprocessed (lemmatized, stopword-free) tokens, uni+bi-grams
      * char level  - on cleaned text, char 3-5 grams, making it robust to typos
    Each FAQ is represented by its question plus paraphrase variants; an FAQ's score is
    the best cosine similarity among its phrasings.
    """

    def __init__(self, faq_path: str | Path = DEFAULT_FAQ_PATH,
                 threshold: float = 0.30, word_weight: float = 0.6):
        data = json.loads(Path(faq_path).read_text(encoding="utf-8"))
        self.topic: str = data.get("topic", "FAQ")
        self.faqs: list[dict] = data["faqs"]
        self.threshold = threshold
        self.word_weight = word_weight

        self._phrases: list[str] = []
        self._owner: list[int] = []  # phrase index -> faq index
        for i, faq in enumerate(self.faqs):
            for phrase in [faq["question"], *faq.get("variants", [])]:
                self._phrases.append(phrase)
                self._owner.append(i)
        self._owner_arr = np.array(self._owner)

        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self._word_matrix = self.word_vec.fit_transform([preprocess_to_string(p) for p in self._phrases])
        self._char_matrix = self.char_vec.fit_transform([clean_text(p) for p in self._phrases])
        self._vocab = sorted({t for p in self._phrases for t in preprocess(p)})
        self._vocab_set = set(self._vocab)

    # ------------------------------------------------------------------ scoring
    def coverage(self, tokens: tuple[str, ...]) -> float:
        """Fraction of query terms the FAQ knows about (fuzzy, so typos still count).

        Off-topic questions ("explain quantum physics") share at most an accidental word
        with the FAQs, so their low coverage pulls the score below the threshold.
        """
        if not tokens:
            return 0.0
        known = sum(
            1 for t in tokens
            if t in self._vocab_set or get_close_matches(t, self._vocab, n=1, cutoff=0.8)
        )
        return known / len(tokens)

    def score_all(self, question: str) -> np.ndarray:
        """Return a similarity score in [0, 1] for every FAQ."""
        tokens = preprocess(question)
        word_q = self.word_vec.transform([" ".join(tokens)])
        char_q = self.char_vec.transform([clean_text(question)])
        word_sim = cosine_similarity(word_q, self._word_matrix)[0]
        char_sim = cosine_similarity(char_q, self._char_matrix)[0]
        phrase_scores = self.word_weight * word_sim + (1 - self.word_weight) * char_sim

        faq_scores = np.zeros(len(self.faqs))
        np.maximum.at(faq_scores, self._owner_arr, phrase_scores)
        return faq_scores * self.coverage(tokens)

    def top_k(self, question: str, k: int = 3) -> list[tuple[dict, float]]:
        scores = self.score_all(question)
        order = np.argsort(scores)[::-1][:k]
        return [(self.faqs[i], float(scores[i])) for i in order]

    # ------------------------------------------------------------------ answer
    def respond(self, question: str) -> MatchResult:
        cleaned = clean_text(question)
        if not cleaned:
            return MatchResult(answer="Please type a question and I'll do my best to help!", intent="empty")

        for pattern, replies in SMALL_TALK:
            if pattern.search(cleaned) and len(cleaned.split()) <= 6:
                return MatchResult(answer=random.choice(replies), intent="small_talk")

        ranked = self.top_k(question, k=4)
        best_faq, best_score = ranked[0]
        others = [faq["question"] for faq, s in ranked[1:] if s >= self.threshold * 0.6]

        if best_score >= self.threshold:
            return MatchResult(
                answer=best_faq["answer"],
                matched_question=best_faq["question"],
                category=best_faq.get("category"),
                score=best_score,
                intent="faq",
                suggestions=others[:2],
            )

        suggestions = [faq["question"] for faq, s in ranked[:3] if s > 0.1]
        msg = "Sorry, I couldn't find a good answer to that. 🤔"
        msg += " Did you mean one of these?" if suggestions else \
            " Try rephrasing, or contact support at support@yeneredat.example."
        return MatchResult(answer=msg, score=best_score, intent="fallback", suggestions=suggestions)

    def categories(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for faq in self.faqs:
            out.setdefault(faq.get("category", "General"), []).append(faq["question"])
        return out
