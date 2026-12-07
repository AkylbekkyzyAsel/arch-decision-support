"""One function for all providers, so every experiment can run on any model.

API keys are always sent in headers, never in URLs, so they cannot leak into error
messages or logs."""
import re
import time
from urllib.parse import quote

import requests

from .config import key_from_env
from .providers import PROVIDERS, provider_kind

# Facts about the most recent call (so a run can report them honestly):
#   temperature_applied  False if the model rejected the temperature setting
#   usage                token counts reported by the provider, if any
#   seconds              wall-clock time of the call
LAST_CALL = {"temperature_applied": True, "usage": {}, "seconds": 0.0}

TIMEOUT = 600          # seconds; long structured answers from reasoning models can be slow
RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 4

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"


class LLMError(RuntimeError):
    pass


def complete(provider: str, model: str, system: str, user: str,
             temperature: float = 0.7, json_mode: bool = False,
             api_key: str | None = None, max_tokens: int = 8000) -> str:
    kind = provider_kind(provider)
    if kind == "demo":
        raise LLMError("Demo mode does not call an LLM.")
    model = model.strip()
    if not model:
        raise LLMError("No model name given.")
    cfg = PROVIDERS[provider]
    key = api_key or key_from_env(cfg["env_vars"])
    if cfg["needs_key"] and not key:
        raise LLMError(f"No API key for {cfg['label']}: paste it in the sidebar or set "
                       f"{' / '.join(cfg['env_vars'])} (e.g. in the `keys` file).")
    LAST_CALL.update(temperature_applied=True, usage={})
    start = time.time()
    try:
        if kind == "gemini":
            text = _gemini(model, system, user, temperature, json_mode, key, max_tokens)
        elif kind == "anthropic":
            text = _anthropic(model, system, user, temperature, key, max_tokens)
        else:
            text = _openai_compat(cfg, model, system, user, temperature, json_mode, key, max_tokens)
    finally:
        LAST_CALL["seconds"] = round(time.time() - start, 1)
    return strip_reasoning(text)


def strip_reasoning(text: str) -> str:
    """Open reasoning models (Qwen3, DeepSeek-R1, ...) may prepend <think>...</think>."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


# ----------------------------------------------------------------------------
# HTTP helper with retries for rate limits and temporary overloads
# ----------------------------------------------------------------------------
def _post(url: str, body: dict, headers: dict, label: str) -> requests.Response:
    for attempt in range(MAX_ATTEMPTS):
        try:
            r = requests.post(url, json=body, headers=headers, timeout=TIMEOUT)
        except requests.exceptions.Timeout:
            raise LLMError(f"{label} did not answer within {TIMEOUT} s. Try a faster model.") from None
        except requests.exceptions.ConnectionError:
            raise LLMError(f"Could not connect to {label} ({url.split('/v1')[0]}). "
                           "Is the service running / are you online?") from None
        if r.status_code in RETRY_STATUS and attempt < MAX_ATTEMPTS - 1:
            wait = _retry_after(r) or 2 ** (attempt + 1)
            if wait > 90:  # a daily quota, not a short burst limit: waiting will not help
                break
            time.sleep(wait)
            continue
        return r
    return r


def _retry_after(r: requests.Response) -> float | None:
    try:
        return float(r.headers.get("retry-after", ""))
    except ValueError:
        return None


def _error_detail(r: requests.Response) -> str:
    try:
        err = r.json().get("error", r.json())
        if isinstance(err, dict):
            return str(err.get("message") or err)[:400]
        return str(err)[:400]
    except ValueError:
        return r.text[:400]


def _raise_for(r: requests.Response, label: str):
    if r.status_code == 200:
        return
    hint = ""
    if r.status_code == 429:
        hint = " (rate limit or free quota used up: wait, or switch model/provider)"
    elif r.status_code in (401, 403):
        hint = " (check the API key)"
    elif r.status_code == 404:
        hint = " (model name not found: use 'List models' in the sidebar)"
    raise LLMError(f"{label} API error {r.status_code}{hint}: {_error_detail(r)}")


# ----------------------------------------------------------------------------
# OpenAI-compatible: Groq, OpenRouter, Mistral, Ollama, OpenAI, ...
# ----------------------------------------------------------------------------
def _openai_compat(cfg, model, system, user, temperature, json_mode, key, max_tokens) -> str:
    label = cfg["label"]
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json", **cfg.get("extra_headers", {})}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    body = {"model": model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": temperature,
            "max_tokens": max_tokens}
    if json_mode:
        body["response_format"] = {"type": "json_object"}

    # Some models reject a parameter; drop/rename it and try again (at most once each).
    for _ in range(4):
        r = _post(url, body, headers, label)
        if r.status_code != 400:
            break
        detail = _error_detail(r).lower()
        if "temperature" in detail and "temperature" in body:
            body.pop("temperature")
            LAST_CALL["temperature_applied"] = False
        elif "max_tokens" in detail and "max_tokens" in body:
            body["max_completion_tokens"] = body.pop("max_tokens")
        elif ("response_format" in detail or "json" in detail) and "response_format" in body:
            body.pop("response_format")  # the prompt still asks for JSON
        else:
            break
    _raise_for(r, label)

    data = r.json()
    choices = data.get("choices") or []
    if not choices:
        raise LLMError(f"{label} returned no answer: {str(data)[:300]}")
    msg = choices[0].get("message") or {}
    text = msg.get("content") or ""
    if isinstance(text, list):  # some providers return content parts
        text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
    if not text.strip():
        raise LLMError(f"{label} returned an empty answer "
                       f"(finish_reason: {choices[0].get('finish_reason', 'unknown')}). "
                       "Reasoning models may need a larger token budget or a different model.")
    LAST_CALL["usage"] = {k: v for k, v in (data.get("usage") or {}).items()
                          if k in ("prompt_tokens", "completion_tokens", "total_tokens")}
    return text


# ----------------------------------------------------------------------------
# Google Gemini
# ----------------------------------------------------------------------------
def _gemini(model, system, user, temperature, json_mode, key, max_tokens) -> str:
    model = model.removeprefix("models/")
    generation_config = {
        "temperature": temperature,
        # Thinking models spend part of this budget on reasoning, so keep it generous.
        "maxOutputTokens": max(max_tokens, 16384),
    }
    if json_mode:
        generation_config["responseMimeType"] = "application/json"
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": generation_config,
    }
    url = GEMINI_URL.format(model=quote(model, safe=""))
    headers = {"x-goog-api-key": key, "Content-Type": "application/json"}
    r = _post(url, body, headers, "Gemini")
    _raise_for(r, "Gemini")

    data = r.json()
    candidates = data.get("candidates") or []
    if not candidates:
        reason = (data.get("promptFeedback") or {}).get("blockReason", "no candidates returned")
        raise LLMError(f"Gemini returned no answer ({reason}).")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if not text:
        raise LLMError("Gemini returned an empty answer "
                       f"(finishReason: {candidates[0].get('finishReason', 'unknown')}).")
    u = data.get("usageMetadata") or {}
    LAST_CALL["usage"] = {"prompt_tokens": u.get("promptTokenCount"),
                          "completion_tokens": u.get("candidatesTokenCount"),
                          "total_tokens": u.get("totalTokenCount")}
    return text


# ----------------------------------------------------------------------------
# Anthropic Claude (REST, no SDK needed)
# ----------------------------------------------------------------------------
def _anthropic(model, system, user, temperature, key, max_tokens) -> str:
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01",
               "content-type": "application/json"}
    body = {"model": model, "system": system, "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": user}]}
    r = _post(ANTHROPIC_URL, body, headers, "Anthropic")
    if r.status_code == 400 and "temperature" in _error_detail(r).lower():
        body.pop("temperature")  # some newer models fix their sampling temperature
        LAST_CALL["temperature_applied"] = False
        r = _post(ANTHROPIC_URL, body, headers, "Anthropic")
    _raise_for(r, "Anthropic")
    data = r.json()
    text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    if not text:
        raise LLMError(f"Anthropic returned an empty answer (stop_reason: {data.get('stop_reason')}).")
    u = data.get("usage") or {}
    LAST_CALL["usage"] = {"prompt_tokens": u.get("input_tokens"),
                          "completion_tokens": u.get("output_tokens")}
    return text


# ----------------------------------------------------------------------------
# Model lists (to find valid model names, esp. free OpenRouter models)
# ----------------------------------------------------------------------------
def list_models(provider: str, api_key: str | None = None, free_only: bool = False) -> list[str]:
    cfg = PROVIDERS[provider]
    kind = cfg["kind"]
    key = api_key or key_from_env(cfg["env_vars"])
    if kind == "demo":
        return ["demo"]
    if kind == "gemini":
        r = requests.get("https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000",
                         headers={"x-goog-api-key": key or ""}, timeout=30)
        _raise_for(r, "Gemini")
        return sorted(m["name"].removeprefix("models/") for m in r.json().get("models", [])
                      if "generateContent" in m.get("supportedGenerationMethods", []))
    if kind == "anthropic":
        r = requests.get("https://api.anthropic.com/v1/models?limit=100", timeout=30,
                         headers={"x-api-key": key or "", "anthropic-version": "2023-06-01"})
        _raise_for(r, "Anthropic")
        return [m["id"] for m in r.json().get("data", [])]
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    r = requests.get(cfg["base_url"].rstrip("/") + "/models", headers=headers, timeout=30)
    _raise_for(r, cfg["label"])
    ids = sorted(m["id"] for m in r.json().get("data", []))
    if free_only:
        ids = [i for i in ids if i.endswith(":free")]
    return ids
