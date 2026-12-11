"""Flask web app serving the FAQ chatbot UI and a JSON chat API."""
from flask import Flask, jsonify, render_template, request

from faqbot import FAQMatcher

app = Flask(__name__)
bot = FAQMatcher()


@app.get("/")
def index():
    return render_template(
        "index.html",
        topic=bot.topic,
        faq_count=len(bot.faqs),
        category_count=len(bot.categories()),
    )


@app.post("/api/chat")
def chat():
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", ""))[:500]
    return jsonify(bot.respond(message).to_dict())


@app.get("/healthz")
def healthz():
    """Health check used by the hosting platform (Railway)."""
    return {"status": "ok"}


@app.get("/api/faqs")
def faqs():
    return jsonify({"topic": bot.topic, "categories": bot.categories()})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
