"""Turn simple rows + a config into a provider-specific batch request file."""
from __future__ import annotations

import re
import string
from typing import Any

from .config import Config

ANTHROPIC_ID = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class PrepareError(ValueError):
    pass


class _Fields(dict):
    def __missing__(self, key: str) -> str:
        raise PrepareError(f"prompt template uses {{{key}}} but the row has no field {key!r}")


def render_prompt(cfg: Config, row: dict[str, Any]) -> str:
    try:
        return string.Formatter().vformat(cfg.prompt, (), _Fields({k: v for k, v in row.items()}))
    except PrepareError:
        raise
    except (ValueError, IndexError, KeyError) as e:
        raise PrepareError(f"bad prompt template {cfg.prompt!r}: {e}") from e


def row_ids(cfg: Config, rows: list[dict[str, Any]]) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for i, row in enumerate(rows):
        raw = row.get(cfg.id_field)
        rid = str(raw) if raw is not None and str(raw) != "" else f"row-{i + 1}"
        if rid in seen:
            raise PrepareError(f"duplicate id {rid!r} (row {i + 1})")
        seen.add(rid)
        if cfg.provider == "anthropic" and not ANTHROPIC_ID.match(rid):
            raise PrepareError(
                f"id {rid!r} is not valid for Anthropic: 1-64 chars of letters, digits, '-' or '_'"
            )
        ids.append(rid)
    return ids


def _messages(cfg: Config, row: dict[str, Any]) -> list[dict[str, Any]]:
    if "messages" in row and isinstance(row["messages"], list):
        return row["messages"]
    return [{"role": "user", "content": render_prompt(cfg, row)}]


def build_request(cfg: Config, rid: str, row: dict[str, Any]) -> dict[str, Any]:
    msgs = _messages(cfg, row)
    if cfg.provider == "openai":
        if cfg.api == "responses":
            body: dict[str, Any] = {"model": cfg.model, "input": msgs}
            if cfg.system:
                body["instructions"] = cfg.system
            if cfg.max_tokens is not None:
                body["max_output_tokens"] = cfg.max_tokens
        else:
            full = ([{"role": "system", "content": cfg.system}] if cfg.system else []) + msgs
            body = {"model": cfg.model, "messages": full}
            if cfg.max_tokens is not None:
                body["max_tokens"] = cfg.max_tokens
        if cfg.temperature is not None:
            body["temperature"] = cfg.temperature
        body.update(cfg.extra)
        return {"custom_id": rid, "method": "POST", "url": cfg.openai_url, "body": body}

    if cfg.provider == "anthropic":
        params: dict[str, Any] = {"model": cfg.model, "max_tokens": cfg.max_tokens, "messages": msgs}
        if cfg.system:
            params["system"] = cfg.system
        if cfg.temperature is not None:
            params["temperature"] = cfg.temperature
        params.update(cfg.extra)
        return {"custom_id": rid, "params": params}

    # gemini
    contents = []
    for m in msgs:
        role = "model" if m.get("role") == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": str(m.get("content", ""))}]})
    req: dict[str, Any] = {"contents": contents}
    if cfg.system:
        req["systemInstruction"] = {"parts": [{"text": cfg.system}]}
    gen: dict[str, Any] = {}
    if cfg.temperature is not None:
        gen["temperature"] = cfg.temperature
    if cfg.max_tokens is not None:
        gen["maxOutputTokens"] = cfg.max_tokens
    if gen:
        req["generationConfig"] = gen
    req.update(cfg.extra)
    return {"key": rid, "request": req}


def prepare(cfg: Config, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ids = row_ids(cfg, rows)
    return [build_request(cfg, rid, row) for rid, row in zip(ids, rows)]
