"""Quick check of one provider/model OUTSIDE the app (is the key valid, how slow is it?).

    py check_llm.py groq --list                          # which models can this key use?
    py check_llm.py openrouter --list --free             # only the free OpenRouter models
    py check_llm.py gemini gemini-3.5-flash-lite         # tiny request
    py check_llm.py groq openai/gpt-oss-120b --full      # a real architecture generation

Keys are read from the `keys` / `.env` file or the environment (GEMINI_API_KEY,
GROQ_API_KEY, OPENROUTER_API_KEY, MISTRAL_API_KEY, ANTHROPIC_API_KEY, OPENAI_API_KEY),
or pass --key YOUR_KEY.
"""
import argparse
import sys
import time

from advisor.config import load_local_keys
from advisor.experiments import requirements_from_example
from advisor.generator import generate_architecture
from advisor.llm_client import LAST_CALL, complete, list_models
from advisor.providers import PROVIDERS, REAL_PROVIDERS
from examples import EXAMPLES


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Check one LLM provider/model")
    p.add_argument("provider", choices=REAL_PROVIDERS)
    p.add_argument("model", nargs="?", help="defaults to the provider's default model")
    p.add_argument("--full", action="store_true", help="run a real architecture generation")
    p.add_argument("--list", action="store_true", help="list the models this key can use")
    p.add_argument("--free", action="store_true", help="with --list: only ':free' models")
    p.add_argument("--key", help="API key (otherwise taken from the keys file / environment)")
    a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles may not be UTF-8
        sys.stdout.reconfigure(errors="replace")
    load_local_keys()
    model = a.model or PROVIDERS[a.provider]["default_model"]

    start = time.time()
    try:
        if a.list:
            for m in list_models(a.provider, a.key, free_only=a.free):
                print(m)
            return 0
        if a.full:
            arch = generate_architecture(requirements_from_example(EXAMPLES["booking_basic"]),
                                         a.provider, model, 0.7, a.key)
            print(f"OK: '{arch.name}' (style {arch.style}), {len(arch.decisions)} decisions")
        else:
            text = complete(a.provider, model, "You are concise.",
                            "Reply with exactly one word: ok", 0.0, api_key=a.key, max_tokens=200)
            print("OK, reply:", text.strip()[:80])
        if LAST_CALL["usage"]:
            print("Tokens:", LAST_CALL["usage"])
    except Exception as exc:
        print(f"FAILED after {time.time() - start:.0f} s: {type(exc).__name__}: {exc}")
        return 1
    print(f"{a.provider}/{model} took {time.time() - start:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
