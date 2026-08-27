"""One tiny interface over two free LLM backends.

Switch with the LLM_BACKEND env var (or edit config.py):
    LLM_BACKEND=ollama  -> fully offline, needs `ollama serve` running
    LLM_BACKEND=gemini  -> free tier API, needs GEMINI_API_KEY
"""

import os
import config


def _ask_ollama(prompt: str) -> str:
    import ollama
    try:
        res = ollama.chat(model=config.OLLAMA_MODEL,
                          messages=[{"role": "user", "content": prompt}],
                          options={"temperature": 0.2})
    except Exception as e:
        raise RuntimeError(
            f"Couldn't reach Ollama ({e}). Is `ollama serve` running, and have "
            f"you pulled the model? Try: ollama pull {config.OLLAMA_MODEL}"
        ) from e
    return res["message"]["content"]


def _ask_gemini(prompt: str) -> str:
    import google.generativeai as genai
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set. Get a free key from "
                           "https://aistudio.google.com/apikey")
    genai.configure(api_key=key)
    model = genai.GenerativeModel(config.GEMINI_MODEL)
    return model.generate_content(
        prompt,
        generation_config={"temperature": 0.2},
    ).text


def ask(prompt: str) -> str:
    backend = config.LLM_BACKEND.lower()
    if backend == "ollama":
        return _ask_ollama(prompt)
    if backend == "gemini":
        return _ask_gemini(prompt)
    raise ValueError(f"Unknown LLM_BACKEND: {config.LLM_BACKEND!r} "
                     "(expected 'ollama' or 'gemini')")
