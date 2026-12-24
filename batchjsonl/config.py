"""Config loading for batchjsonl (TOML via the stdlib tomllib, or JSON)."""
from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROVIDERS = ("openai", "anthropic", "gemini")
OPENAI_APIS = ("chat", "responses")

_KNOWN = {
    "provider", "model", "api", "system", "prompt", "id_field", "temperature",
    "max_tokens", "extra", "input",
}


class ConfigError(ValueError):
    pass


@dataclass
class Config:
    provider: str
    model: str
    api: str = "chat"  # OpenAI only: "chat" (/v1/chat/completions) or "responses" (/v1/responses)
    system: str | None = None
    prompt: str = "{prompt}"  # template; {column} / {field} placeholders filled from each row
    id_field: str = "id"
    temperature: float | None = None
    max_tokens: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)  # merged into each request body
    input: dict[str, Any] = field(default_factory=dict)  # input-file options (reserved)

    @property
    def openai_url(self) -> str:
        return "/v1/responses" if self.api == "responses" else "/v1/chat/completions"


def from_dict(data: dict[str, Any]) -> Config:
    unknown = sorted(set(data) - _KNOWN)
    if unknown:
        raise ConfigError(f"unknown config key(s): {', '.join(unknown)}")
    if "provider" not in data:
        raise ConfigError("config must set 'provider' (openai, anthropic or gemini)")
    if "model" not in data:
        raise ConfigError("config must set 'model'")
    provider = str(data["provider"]).lower()
    if provider not in PROVIDERS:
        raise ConfigError(f"provider must be one of {', '.join(PROVIDERS)}, got {provider!r}")
    api = str(data.get("api", "chat")).lower()
    if api not in OPENAI_APIS:
        raise ConfigError(f"api must be 'chat' or 'responses', got {api!r}")
    if provider == "anthropic" and data.get("max_tokens") is None:
        raise ConfigError("anthropic requires 'max_tokens'")
    extra = data.get("extra", {})
    if not isinstance(extra, dict):
        raise ConfigError("'extra' must be a table/object")
    return Config(
        provider=provider,
        model=str(data["model"]),
        api=api,
        system=data.get("system"),
        prompt=str(data.get("prompt", "{prompt}")),
        id_field=str(data.get("id_field", "id")),
        temperature=data.get("temperature"),
        max_tokens=data.get("max_tokens"),
        extra=dict(extra),
        input=dict(data.get("input", {}) or {}),
    )


def load_config(path: str | Path) -> Config:
    p = Path(path)
    raw = p.read_bytes()
    if p.suffix.lower() == ".json":
        data = json.loads(raw)
    else:
        data = tomllib.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ConfigError("config must be a table/object")
    return from_dict(data)
