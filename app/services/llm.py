import os
import logging
from typing import Optional

import requests

logger = logging.getLogger(__name__)

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120"))


def _build_prompt(prompt: str) -> str:
    return prompt


class OllamaLLM:
    def __init__(self, model: str = OLLAMA_MODEL, host: str = OLLAMA_HOST):
        logger.info("Using Ollama model %s on %s", model, host)
        self.model = model
        self.host = host

    def generate(self, prompt: str, max_new_tokens: int = 128, temperature: float = 0.2) -> str:
        payload = {
            "model": self.model,
            "prompt": _build_prompt(prompt),
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "stream": False,
        }
        try:
            response = requests.post(
                f"{self.host}/api/generate",
                json=payload,
                timeout=OLLAMA_TIMEOUT,
            )
            response.raise_for_status()
            data = response.json()
            generated = data.get("response", "")
            if not generated:
                raise RuntimeError("Ollama response was empty")
            return generated.strip()
        except Exception as e:
            logger.exception("Ollama generation failed")
            raise RuntimeError("LLM generation failed") from e


_default_llm: Optional[OllamaLLM] = None


def get_default_llm() -> OllamaLLM:
    global _default_llm
    if _default_llm is None:
        _default_llm = OllamaLLM()
    return _default_llm
