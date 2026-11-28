"""Localhost-only Ollama REST API client for offline answer generation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterator, Protocol

import requests

from src.config import DEFAULT_EMBEDDING_MODELS, DEFAULT_OLLAMA_URL, validate_localhost_url


class LLMClient(Protocol):
    def is_available(self) -> bool: ...
    def list_models(self) -> list[str]: ...
    def generate(self, model: str, system_prompt: str, user_prompt: str) -> str: ...


@dataclass(slots=True)
class OllamaStatus:
    available: bool
    models: list[str]
    error: str | None = None
    model_details: list[dict[str, Any]] = field(default_factory=list)


class OllamaClient:
    """Strictly localhost HTTP client for Ollama (/api/tags and /api/chat)."""

    def __init__(self, base_url: str = DEFAULT_OLLAMA_URL, timeout: float = 90.0) -> None:
        self.base_url = validate_localhost_url(base_url)
        self.timeout = timeout

    def check_status(self) -> OllamaStatus:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=2.5)
            resp.raise_for_status()
            payload = resp.json()
            raw_models = [
                m for m in payload.get("models", [])
                if isinstance(m, dict) and m.get("name")
            ]
            # Sort smallest models first so low-RAM machines default to a model that fits cleanly
            raw_models.sort(key=lambda m: int(m.get("size") or 0))
            models = [m["name"] for m in raw_models]
            details = [
                {
                    "name": m["name"],
                    "size_gb": round(int(m.get("size") or 0) / (1024 ** 3), 2),
                    "parameter_size": (m.get("details") or {}).get("parameter_size", ""),
                    "family": (m.get("details") or {}).get("family", ""),
                }
                for m in raw_models
            ]
            return OllamaStatus(available=True, models=models, model_details=details)
        except Exception as exc:
            return OllamaStatus(available=False, models=[], error=str(exc), model_details=[])

    def is_available(self) -> bool:
        return self.check_status().available

    def list_models(self) -> list[str]:
        return self.check_status().models

    def detect_embedding_model(self) -> str | None:
        """Return the best locally installed embedding model name, or None if unavailable."""
        status = self.check_status()
        if not status.available or not status.models:
            return None
        installed = status.models
        lower_map = {m.lower(): m for m in installed}
        for pref in DEFAULT_EMBEDDING_MODELS:
            if pref.lower() in lower_map:
                return lower_map[pref.lower()]
        # Match any installed model whose name clearly indicates embeddings
        for m in installed:
            if "embed" in m.lower() or "minilm" in m.lower():
                return m
        return None

    def embed_texts(self, model: str, texts: list[str]) -> list[list[float]]:
        """Compute local vector embeddings via Ollama /api/embed (or /api/embeddings fallback)."""
        if not texts:
            return []
        chosen_model = (model or "").strip()
        if not chosen_model:
            raise ValueError("No embedding model specified.")

        resp = requests.post(
            f"{self.base_url}/api/embed",
            json={"model": chosen_model, "input": texts},
            timeout=self.timeout,
        )
        if resp.status_code == 404:
            # Older Ollama versions only expose single-prompt /api/embeddings
            vectors: list[list[float]] = []
            for item in texts:
                r2 = requests.post(
                    f"{self.base_url}/api/embeddings",
                    json={"model": chosen_model, "prompt": item},
                    timeout=self.timeout,
                )
                r2.raise_for_status()
                vec = r2.json().get("embedding") or []
                vectors.append([float(x) for x in vec])
            return vectors

        if not resp.ok:
            detail = ""
            try:
                detail = resp.json().get("error") or resp.text[:200]
            except Exception:
                detail = resp.text[:200]
            raise RuntimeError(f"Ollama embed HTTP {resp.status_code}: {detail}")

        data = resp.json()
        embeddings = data.get("embeddings") or []
        return [[float(x) for x in vec] for vec in embeddings]

    def generate_stream(
        self, model: str, system_prompt: str, user_prompt: str
    ) -> Iterator[str]:
        """Stream answer tokens live from Ollama /api/chat on localhost."""
        chosen_model = (model or "").strip()
        if not chosen_model:
            raise ValueError("No Ollama model specified.")

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        base_payload = {
            "model": chosen_model,
            "messages": messages,
            "stream": True,
            "keep_alive": "10m",
            "options": {
                "temperature": 0.1,
                "num_predict": 400,
                "num_ctx": 3072,
            },
        }

        payload_with_no_think = {**base_payload, "think": False}
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json=payload_with_no_think,
            stream=True,
            timeout=(10.0, self.timeout),
        )
        if resp.status_code == 400:
            resp.close()
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json=base_payload,
                stream=True,
                timeout=(10.0, self.timeout),
            )

        with resp:
            if not resp.ok:
                detail = ""
                try:
                    detail = resp.json().get("error") or resp.text[:200]
                except Exception:
                    detail = resp.text[:200]
                raise RuntimeError(f"Ollama HTTP {resp.status_code}: {detail}")

            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                try:
                    chunk = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                if "error" in chunk:
                    raise RuntimeError(str(chunk["error"]))
                token = ((chunk.get("message") or {}).get("content")) or ""
                if token:
                    yield token

    def generate(self, model: str, system_prompt: str, user_prompt: str) -> str:
        """Call Ollama /api/chat locally with deterministic low temperature."""
        chosen_model = (model or "").strip()
        if not chosen_model:
            raise ValueError("No Ollama model specified.")

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        base_payload = {
            "model": chosen_model,
            "messages": messages,
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": 0.1,
                "num_predict": 400,
                "num_ctx": 3072,
            },
        }

        # Disable verbose chain-of-thought on thinking-capable models (e.g. gemma4) when supported
        payload_with_no_think = {**base_payload, "think": False}
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json=payload_with_no_think,
            timeout=self.timeout,
        )
        if resp.status_code == 400:
            # Older Ollama versions or models that reject the 'think' parameter
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json=base_payload,
                timeout=self.timeout,
            )

        if not resp.ok:
            detail = ""
            try:
                detail = resp.json().get("error") or resp.text[:200]
            except Exception:
                detail = resp.text[:200]
            raise RuntimeError(f"Ollama HTTP {resp.status_code}: {detail}")

        data = resp.json()
        message = data.get("message") or {}
        content = (message.get("content") or "").strip()
        return content

    def pull_model_stream(self, model: str) -> Iterator[dict[str, Any]]:
        """Stream live download progress events from Ollama /api/pull on localhost."""
        chosen_model = (model or "").strip()
        if not chosen_model:
            raise ValueError("Model name cannot be empty.")

        with requests.post(
            f"{self.base_url}/api/pull",
            json={"name": chosen_model, "stream": True},
            stream=True,
            timeout=(10.0, 600.0),
        ) as resp:
            if not resp.ok:
                detail = resp.text[:250]
                raise RuntimeError(f"Ollama pull failed (HTTP {resp.status_code}): {detail}")

            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                try:
                    event = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                if "error" in event:
                    raise RuntimeError(str(event["error"]))
                total = int(event.get("total") or 0)
                completed = int(event.get("completed") or 0)
                percent = round((completed / total) * 100.0, 1) if total > 0 else None
                yield {
                    "status": event.get("status", "downloading"),
                    "completed": completed,
                    "total": total,
                    "percent": percent,
                }
