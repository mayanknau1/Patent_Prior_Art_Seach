import json
import os
import re
import time

try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass

DEFAULTS = {
    "ollama": ("http://localhost:11434/v1", "llama3.1:8b", "ollama"),
    "groq": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile", None),
    "openai": (None, "gpt-4o-mini", None),
}


def get_llm():
    provider = os.getenv("LLM_PROVIDER", "ollama").lower()
    if provider == "mock":
        return MockLLM()
    from langchain_openai import ChatOpenAI
    base_url, model, key = DEFAULTS[provider]
    key = key or os.getenv(f"{provider.upper()}_API_KEY")
    return ChatOpenAI(model=os.getenv("LLM_MODEL", model), base_url=base_url,
                      api_key=key, temperature=0)


TOKENS = {"total": 0, "calls": 0}      


def _call(llm, prompt):
    res = llm.invoke(prompt)
    usage = getattr(res, "usage_metadata", None) or {}
    TOKENS["total"] += int(usage.get("total_tokens", 0) or 0)
    TOKENS["calls"] += 1
    return res.content


def ask(llm, prompt: str, tries: int = 8) -> str:
    """Call the model. If the free plan's rate limit is hit (429), wait and try again."""
    for attempt in range(tries):
        try:
            return _call(llm, prompt)
        except Exception as e:
            msg = str(e)
            if "429" not in msg and "rate limit" not in msg.lower():
                raise
            if "per day" in msg or "(TPD)" in msg or "(RPD)" in msg:
                raise DailyLimitError("Daily token limit reached for this model. "
                                      "Results so far are saved; run again later.") from e
            m = re.search(r"try again in ([\d.]+)(ms|s)", msg)
            wait = float(m.group(1)) / (1000 if m and m.group(2) == "ms" else 1) if m else 0
            wait = max(wait, 10 * (attempt + 1))   # tokens-per-minute limits need a real pause
            print(f"    rate limit hit, waiting {wait:.0f}s ...", flush=True)
            time.sleep(wait)
    return _call(llm, prompt)


def ask_json(llm, prompt: str, default):
    """Ask for JSON and parse it. Small models often add extra text, so we dig it out."""
    text = ask(llm, prompt + "\n\nAnswer with JSON only, no other text.")
    m = re.search(r"(\{.*\}|\[.*\])", text, re.S)
    if not m:
        return default
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return default


class DailyLimitError(RuntimeError):
    """The provider's tokens-per-day budget is used up. Waiting minutes won't help."""


class _Msg:
    def __init__(self, content):
        self.content = content


class MockLLM:
    """Pretends to be an LLM so the graph can be tested without any model."""

    def invoke(self, prompt):
        if "FEATURES" in prompt:
            return _Msg('{"problem": "mock problem", "features": ["sensor", "controller", "housing"]}')
        if "QUERIES" in prompt:
            words = re.findall(r"[a-z]{5,}", prompt.lower().split("invention:")[-1])[:12]
            qs = [" ".join(words[i:i + 4]) for i in range(0, len(words), 4)] or ["device"]
            return _Msg(json.dumps({"queries": qs}))
        if "JUDGE" in prompt:
            ids = re.findall(r"\[(P\d+)\]", prompt)
            return _Msg(json.dumps({"scores": [{"id": i, "score": 5, "reason": "mock"} for i in ids]}))
        return _Msg("mock report")
