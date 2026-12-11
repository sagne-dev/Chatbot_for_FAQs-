const messages = document.getElementById("messages");
const form = document.getElementById("chat-form");
const input = document.getElementById("input");
const quick = document.getElementById("quick");
const faqList = document.getElementById("faq-list");

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function scrollDown() { messages.scrollTop = messages.scrollHeight; }

function chips(container, questions) {
  if (!questions || !questions.length) return;
  const wrap = el("div", "chips");
  questions.forEach(q => {
    const b = el("button", "chip", q);
    b.type = "button";
    b.onclick = () => send(q);
    wrap.appendChild(b);
  });
  container.appendChild(wrap);
}

function addUser(text) {
  messages.appendChild(el("div", "msg user", text));
  scrollDown();
}

function addBot(data) {
  const m = el("div", "msg bot");
  m.appendChild(document.createTextNode(data.answer));
  if (data.intent === "faq") {
    const meta = el("span", "meta");
    const pct = Math.round(data.score * 100);
    const level = pct >= 60 ? "high" : pct >= 40 ? "mid" : "low";
    meta.append("Matched: “" + data.matched_question + "” · ");
    meta.appendChild(el("span", "conf " + level, pct + "% match"));
    m.appendChild(meta);
    if (data.suggestions.length) {
      m.appendChild(el("span", "meta", "Related questions:"));
    }
  }
  chips(m, data.suggestions);
  messages.appendChild(m);
  scrollDown();
}

function addTyping() {
  const t = el("div", "msg bot typing");
  t.innerHTML = "<span></span><span></span><span></span>";
  messages.appendChild(t);
  scrollDown();
  return t;
}

async function send(text) {
  text = text.trim();
  if (!text) return;
  quick.innerHTML = "";
  addUser(text);
  input.value = "";
  const typing = addTyping();
  try {
    const [res] = await Promise.all([
      fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text }),
      }),
      new Promise(r => setTimeout(r, 350)), // small delay so the typing indicator is visible
    ]);
    const data = await res.json();
    typing.remove();
    addBot(data);
  } catch (err) {
    typing.remove();
    addBot({ answer: "⚠️ Couldn't reach the server. Please try again.", intent: "error", suggestions: [] });
  }
  input.focus();
}

form.addEventListener("submit", e => { e.preventDefault(); send(input.value); });

async function loadFaqs() {
  const res = await fetch("/api/faqs");
  const data = await res.json();
  faqList.innerHTML = "";
  Object.entries(data.categories).forEach(([cat, qs], i) => {
    const d = el("details");
    if (i === 0) d.open = true;
    d.appendChild(el("summary", null, `${cat} (${qs.length})`));
    qs.forEach(q => {
      const b = el("button", null, q);
      b.type = "button";
      b.onclick = () => send(q);
      d.appendChild(b);
    });
    faqList.appendChild(d);
  });
}

addBot({
  answer: "Hi! 👋 I'm the FAQ assistant. Ask me about orders, shipping, returns, payments, discounts or your account.",
  intent: "greeting",
  suggestions: [],
});
chips(quick, ["Where is my package?", "How do I return an item?", "Do you ship internationally?", "What payment methods do you accept?"]);
loadFaqs();
input.focus();
