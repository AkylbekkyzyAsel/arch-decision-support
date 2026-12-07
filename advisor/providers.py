"""Registry of LLM providers the prototype can call.

`kind` decides which client code is used:
  demo           canned output, no network (for showing the UI only)
  gemini         Google Gemini REST API
  anthropic      Anthropic Messages REST API
  openai_compat  any OpenAI-compatible /chat/completions endpoint
                 (Groq, OpenRouter, Mistral, Ollama, OpenAI, ...)

Model names change often: every default is only a starting point and is editable in
the sidebar. Use "List models" in the sidebar (or `py check_llm.py <provider> --list`)
to see what your key can actually use today.
"""

PROVIDERS = {
    "demo": {
        "label": "Demo (no API, synthetic output)",
        "kind": "demo",
        "default_model": "demo",
        "needs_key": False,
        "env_vars": (),
        "cost": "free",
        "note": "Canned output, not an LLM. Only for showing the interface.",
    },
    "gemini": {
        "label": "Google Gemini",
        "kind": "gemini",
        "default_model": "gemini-3.5-flash-lite",
        "needs_key": True,
        "env_vars": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "cost": "free tier",
        "note": "Free key at aistudio.google.com (Flash / Flash-Lite models). Low daily request limits; "
                "free-tier prompts may be used by Google to improve its products.",
    },
    "groq": {
        "label": "Groq (open models)",
        "kind": "openai_compat",
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "openai/gpt-oss-120b",
        "needs_key": True,
        "env_vars": ("GROQ_API_KEY",),
        "cost": "free tier",
        "note": "Free key at console.groq.com, no card. Roughly 30 requests/min and ~1,000/day, "
                "small tokens-per-minute cap.",
    },
    "openrouter": {
        "label": "OpenRouter (':free' models)",
        "kind": "openai_compat",
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "openai/gpt-oss-20b:free",
        "needs_key": True,
        "env_vars": ("OPENROUTER_API_KEY",),
        "cost": "free models + paid",
        "note": "One key for many vendors. Models ending in ':free' cost nothing (about 50 requests/day; "
                "more after a one-time $10 top-up). The same key runs paid models (Claude, GPT, ...) on credits.",
        "extra_headers": {"X-Title": "Architecture Decision Support prototype"},
    },
    "mistral": {
        "label": "Mistral",
        "kind": "openai_compat",
        "base_url": "https://api.mistral.ai/v1",
        "default_model": "mistral-small-latest",
        "needs_key": True,
        "env_vars": ("MISTRAL_API_KEY",),
        "cost": "free 'Experiment' plan (if available)",
        "note": "Key at console.mistral.ai. The free plan has low rate limits and may use data for training.",
    },
    "ollama": {
        "label": "Ollama (local, offline)",
        "kind": "openai_compat",
        "base_url": "http://localhost:11434/v1",
        "default_model": "llama3.1:8b",
        "needs_key": False,
        "env_vars": (),
        "cost": "free (your own computer)",
        "note": "Install from ollama.com, then `ollama pull llama3.1:8b`. Slow on a laptop without a GPU.",
    },
    "anthropic": {
        "label": "Anthropic Claude (paid)",
        "kind": "anthropic",
        "default_model": "claude-haiku-5-5",
        "needs_key": True,
        "env_vars": ("ANTHROPIC_API_KEY",),
        "cost": "paid (prepaid credits)",
        "note": "Key and credits at console.anthropic.com. Haiku is cheapest; Sonnet/Opus for the final runs.",
    },
    "openai": {
        "label": "OpenAI (paid)",
        "kind": "openai_compat",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-5-mini",
        "needs_key": True,
        "env_vars": ("OPENAI_API_KEY",),
        "cost": "paid (prepaid credits)",
        "note": "Key and credits at platform.openai.com.",
    },
}

# Providers that make real LLM calls (everything except the canned demo mode).
REAL_PROVIDERS = [p for p, c in PROVIDERS.items() if c["kind"] != "demo"]


def provider_kind(provider: str) -> str:
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider: {provider}")
    return PROVIDERS[provider]["kind"]
