"""Open-weight LLM inference client supporting Ollama (local), OpenRouter, Groq,
Together AI, and Hugging Face Inference via OpenAI-compatible Chat Completions API.
Enforces strict open-weight allowlist (disallowing GPT-4o, Claude, Gemini, etc.).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import yaml

DISALLOWED_MODEL_SUBSTRINGS = ("gpt-4", "gpt-3.5", "claude", "gemini", "o1-", "o3-", "sonnet", "opus")


@dataclass
class LLMResponse:
    content: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    provider_used: str
    provider_model_id: str


def load_model_config(config_path: str | Path | None = None) -> dict[str, Any]:
    if config_path is None:
        config_path = Path(__file__).resolve().parents[1] / "models" / "config.yaml"
    return yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))


class OpenWeightClient:
    """Unified client enforcing open-weight allowlist and recording latency/token/cost telemetry."""

    def __init__(self, config_path: str | Path | None = None) -> None:
        self.config = load_model_config(config_path)
        self.providers = self.config["providers"]
        self.models = self.config["models"]
        self.defaults = self.config.get("evaluation_defaults", {})

    def list_allowed_models(self) -> list[str]:
        return list(self.models.keys())

    def resolve_provider(self, model_key: str, preferred_provider: str = "auto") -> tuple[str, dict[str, Any], str]:
        low = model_key.lower()
        if any(bad in low for bad in DISALLOWED_MODEL_SUBSTRINGS):
            raise ValueError(
                f"Disallowed closed/proprietary model {model_key!r}. "
                "Part B strictly permits only open-weight Qwen, DeepSeek, or gpt-oss-20b."
            )
        if model_key not in self.models:
            raise KeyError(
                f"Unknown open-weight model {model_key!r}. Allowed keys: {list(self.models.keys())}"
            )

        model_cfg = self.models[model_key]
        candidates = (
            [preferred_provider]
            if preferred_provider != "auto"
            else model_cfg.get("provider_priority", [])
        )
        for prov_name in candidates:
            prov_cfg = self.providers.get(prov_name)
            if not prov_cfg:
                continue
            env_var = prov_cfg.get("api_key_env", "")
            if env_var:
                val = os.environ.get(env_var, "").strip()
                if val and not self._is_placeholder_key(val):
                    return prov_name, prov_cfg, model_cfg["provider_model_ids"][prov_name]
            elif prov_name == "ollama":
                # Check if local Ollama is reachable
                if self._check_ollama(prov_cfg["base_url"]):
                    return prov_name, prov_cfg, model_cfg["provider_model_ids"][prov_name]

        raise RuntimeError(
            f"No active provider endpoint or API key found for open-weight model {model_key!r}. "
            "Set one of OPENROUTER_API_KEY, GROQ_API_KEY, TOGETHER_API_KEY, HF_TOKEN, "
            "or start a local Ollama server at http://localhost:11434 (or pass --dry-run)."
        )

    @staticmethod
    def _is_placeholder_key(val: str) -> bool:
        low = val.lower()
        return (
            "..." in val
            or "your-key" in low
            or "your_" in low
            or "replace" in low
            or val.startswith("<")
        )

    @staticmethod
    def _check_ollama(base_url: str) -> bool:
        try:
            tags_url = base_url.rstrip("/").removesuffix("/v1") + "/api/tags"
            r = httpx.get(tags_url, timeout=1.5)
            return r.status_code == 200
        except Exception:
            return False

    def complete(
        self,
        model_key: str,
        messages: list[dict[str, str]],
        params: dict[str, Any] | None = None,
        variant_config: dict[str, Any] | None = None,
        provider: str = "auto",
    ) -> LLMResponse:
        prov_name, prov_cfg, provider_model_id = self.resolve_provider(model_key, provider)
        model_cfg = self.models[model_key]
        params = dict(params or {})
        variant_config = dict(variant_config or {})

        payload: dict[str, Any] = {
            "model": provider_model_id,
            "messages": messages,
            "temperature": params.get("temperature", self.defaults.get("temperature", 0.0)),
            "max_tokens": params.get("max_tokens", 1024),
        }
        if "seed" in params and prov_name != "huggingface":
            payload["seed"] = params["seed"]

        if variant_config.get("response_format") == "json_object" and prov_name in {
            "openrouter",
            "groq",
            "together",
            "ollama",
        }:
            payload["response_format"] = {"type": "json_object"}

        if "reasoning_effort" in variant_config and "gpt-oss" in model_key:
            payload["reasoning_effort"] = variant_config["reasoning_effort"]

        headers = {"Content-Type": "application/json"}
        env_var = prov_cfg.get("api_key_env", "")
        if env_var:
            token = os.environ[env_var]
            headers[prov_cfg["auth_header"]] = f"{prov_cfg.get('auth_prefix', 'Bearer ')}{token}"

        url = prov_cfg["base_url"].rstrip("/") + "/chat/completions"
        timeout = float(self.defaults.get("timeout_seconds", 90))

        t0 = time.perf_counter()
        resp = httpx.post(url, headers=headers, json=payload, timeout=timeout)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code in (401, 403):
            env_hint = prov_cfg.get("api_key_env", "API_KEY")
            raise RuntimeError(
                f"Authentication failed ({resp.status_code}) for provider '{prov_name}' "
                f"({url}). Check that '{env_hint}' is a valid, active API key, switch providers "
                f"with '--provider groq|together|huggingface|ollama', or run '--dry-run'. "
                f"Server detail: {resp.text[:200]}"
            )
        resp.raise_for_status()
        data = resp.json()

        choice = data["choices"][0]["message"]
        content = choice.get("content") or ""
        usage = data.get("usage", {})
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))
        cost = (
            (in_tok / 1_000_000.0) * float(model_cfg.get("cost_per_1m_input_usd", 0.0))
            + (out_tok / 1_000_000.0) * float(model_cfg.get("cost_per_1m_output_usd", 0.0))
        )
        return LLMResponse(
            content=content,
            latency_ms=elapsed_ms,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=cost,
            provider_used=prov_name,
            provider_model_id=provider_model_id,
        )
