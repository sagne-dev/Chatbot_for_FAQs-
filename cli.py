"""Terminal version of the FAQ chatbot. Run: python cli.py  (add --debug to see scores)."""
import sys

from faqbot import FAQMatcher


def main() -> None:
    debug = "--debug" in sys.argv
    bot = FAQMatcher()
    print(f"🤖 {bot.topic} FAQ Bot - type 'quit' to exit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"quit", "exit", "q"}:
            break
        result = bot.respond(question)
        print(f"Bot: {result.answer}")
        for s in result.suggestions:
            print(f"     • {s}")
        if debug:
            print(f"     [intent={result.intent} score={result.score:.3f} match={result.matched_question!r}]")
        print()
    print("Bot: Goodbye! 👋")


if __name__ == "__main__":
    main()
