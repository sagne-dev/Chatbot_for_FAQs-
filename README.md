# FAQ Chatbot (NLTK + TF-IDF cosine similarity)

A chatbot that answers questions about a (fictional) online store, **yeneRedat**, by matching
the user's question to the most similar FAQ.

## How it works

1. **FAQ collection** – `data/faqs.json` holds 32 FAQs in 8 categories (orders, shipping, returns,
   payments, discounts, account, products, support). Each FAQ has a canonical question, a few
   paraphrase *variants* and an answer. Edit this file to use your own topic.
2. **Preprocessing (NLTK)** – `faqbot/preprocess.py`
   - lowercase, strip URLs/emails/punctuation, expand contractions (`can't`, `doesnt` → `not`)
   - tokenize with NLTK's `TreebankWordTokenizer`
   - remove NLTK English stopwords, bundled in `faqbot/stopwords_en.txt` (keeping meaningful ones like *not*, *free*, *without*)
   - stem with NLTK's `SnowballStemmer`
   - normalise domain synonyms (*parcel → package*, *coupon → promo*, *delivery → shipping*, ...)
3. **Matching** – `faqbot/matcher.py`
   - word-level TF-IDF (uni- and bi-grams) on preprocessed tokens
   - character-level TF-IDF (3–5-grams) on cleaned text, so typos still match (`pasword`, `ordr`)
   - score = 0.6 × word cosine + 0.4 × char cosine; an FAQ's score is its best-matching phrasing
   - the score is multiplied by *vocabulary coverage* (share of query words the FAQs know), so
     off-topic questions don't match by accident
   - small-talk intents (hi / thanks / bye / who are you) are handled with regex patterns
   - below the threshold (0.30) the bot says it doesn't know and suggests the closest questions
4. **Chat UI** – Flask app (`app.py`) serving a single self-contained page (`templates/index.html`):
   full-screen video hero with a glass composer card, match-confidence badges, clickable
   suggestions, an "All topics" popover to browse every FAQ, and responsive desktop / tablet / phone
   layouts. There's also a terminal version (`cli.py`).

## Run it

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
python app.py          # open http://127.0.0.1:5000
python cli.py --debug  # terminal chat with scores
pytest -q              # tests
```

NLTK's English stopwords list is bundled in `faqbot/stopwords_en.txt`, so nothing is downloaded at runtime.

## Deploy (Vercel)

Vercel runs the Flask app as a serverless function with no extra config: it finds the `app`
object in `app.py`, installs `requirements.txt` and uses Python 3.12 from `.python-version`.
`.vercelignore` keeps tests and dev files out of the bundle.

In Vercel: **Add New → Project →** import this GitHub repo **→ Deploy**. Leave Framework Preset,
Build Command and Output Directory on their defaults. Every push to `main` redeploys automatically.

The first request after the app has been idle takes a few seconds (cold start).

## Deploy (Railway)

The repo is ready for [Railway](https://railway.com):

- `requirements.txt` – production dependencies (includes `gunicorn`); `requirements-dev.txt` adds `pytest`
- `.python-version` – Python 3.12
- `railway.json` – start command (`gunicorn app:app --bind 0.0.0.0:$PORT`) and health check on `/healthz`

In Railway: **New Project → Deploy from GitHub repo →** pick this repo, wait for the build, then
open the service's **Settings → Networking → Generate Domain** to get a public URL.
Every push to `main` redeploys automatically.

## API

- `POST /api/chat` `{"message": "where is my parcel"}` →
  `{"answer": ..., "matched_question": ..., "category": ..., "score": 0.83, "intent": "faq", "suggestions": [...]}`
- `GET /api/faqs` → all FAQ questions grouped by category
