import pytest

from faqbot import FAQMatcher
from faqbot.preprocess import clean_text, preprocess


@pytest.fixture(scope="module")
def bot():
    return FAQMatcher()


def test_clean_text():
    assert clean_text("Where's my ORDER?!  https://x.com") == "where s my order"
    assert clean_text("I can't log in") == "i ca not log in"


def test_preprocess_removes_stopwords_and_stems():
    tokens = preprocess("I am tracking my packages")
    assert tokens == ("track", "packag")
    assert "am" not in tokens and "my" not in tokens


@pytest.mark.parametrize("question, expected", [
    ("where is my parcel", "How can I track my order?"),
    ("I want my money back", "When will I get my refund?"),
    ("do u deliver overseas", "Do you ship internationally?"),
    ("can i pay with paypal", "What payment methods do you accept?"),
    ("forgot my pasword", "How do I reset my password?"),          # typo
    ("how long does delivery take", "How long does shipping take?"),
    ("my coupon doesnt work", "Why is my promo code not working?"),
    ("item arrived broken", "What should I do if my package is lost or damaged?"),
    ("whats the phone number for support", "How can I contact customer service?"),
    ("is there a size chart", "How do I know which size to choose?"),
    ("can I buy without creating an account", "Do I need an account to place an order?"),
    ("buy now pay later", "Can I pay in installments?"),
])
def test_faq_matching(bot, question, expected):
    result = bot.respond(question)
    assert result.intent == "faq", (question, result.to_dict())
    assert result.matched_question == expected, (question, result.to_dict())


@pytest.mark.parametrize("text", ["hello", "Hi there", "thanks a lot", "bye"])
def test_small_talk(bot, text):
    assert bot.respond(text).intent == "small_talk"


@pytest.mark.parametrize("text", ["what is the capital of mongolia", "explain quantum physics", "tell me a joke"])
def test_fallback(bot, text):
    assert bot.respond(text).intent == "fallback"


def test_empty(bot):
    assert bot.respond("   ?! ").intent == "empty"


def test_api():
    from app import app
    client = app.test_client()
    r = client.post("/api/chat", json={"message": "how do I return a product"})
    assert r.status_code == 200
    assert r.get_json()["matched_question"] == "How do I return a product?"
    assert client.get("/api/faqs").status_code == 200
    assert client.get("/").status_code == 200
    assert client.get("/healthz").get_json() == {"status": "ok"}
