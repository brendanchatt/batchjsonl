"""Normalize provider batch results into one table, joined back to the input rows by id.

Statuses:
  ok         finished normally with text
  truncated  hit the output token limit (OpenAI finish_reason=length / incomplete,
             Anthropic stop_reason=max_tokens, Gemini finishReason=MAX_TOKENS)
  refused    refusal, content filter, or safety block
  error      provider error, expired, canceled, or an unreadable response
  missing    the id was submitted but no result came back
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import Config
from .prepare import row_ids

RETRYABLE_STATUSES = ("error", "missing")


@dataclass
class CollectResult:
    rows: list[dict[str, Any]]
    retry_rows: list[dict[str, Any]] = field(default_factory=list)
    unknown_ids: list[str] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        c: dict[str, int] = {}
        for r in self.rows:
            c[r["status"]] = c.get(r["status"], 0) + 1
        return c


def _rec(rid: str, status: str, text: str | None = None, inp: Any = None, out: Any = None,
         finish: str | None = None, error: str | None = None) -> dict[str, Any]:
    return {"id": rid, "status": status, "text": text, "input_tokens": inp,
            "output_tokens": out, "finish_reason": finish, "error": error}


def _join_text(parts: list[Any], key: str = "text") -> str:
    return "".join(str(p.get(key, "")) for p in parts if isinstance(p, dict) and p.get("type", "text") in ("text", "output_text"))


def parse_openai(line: dict[str, Any]) -> dict[str, Any]:
    rid = str(line.get("custom_id"))
    err = line.get("error")
    resp = line.get("response") or {}
    if err:
        msg = err.get("message") if isinstance(err, dict) else str(err)
        code = err.get("code") if isinstance(err, dict) else None
        return _rec(rid, "error", error=f"{code}: {msg}" if code else str(msg))
    code = resp.get("status_code")
    body = resp.get("body") or {}
    if code is not None and int(code) >= 400:
        e = body.get("error") if isinstance(body, dict) else None
        return _rec(rid, "error", error=f"HTTP {code}: {(e or {}).get('message', '')}".strip())
    if code == 0 or not body:
        return _rec(rid, "error", error="no response body (silent drop)")

    if "choices" in body:  # /v1/chat/completions
        ch = (body.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        text = msg.get("content")
        if isinstance(text, list):
            text = _join_text(text)
        finish = ch.get("finish_reason")
        usage = body.get("usage") or {}
        inp, out = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if msg.get("refusal"):
            return _rec(rid, "refused", text, inp, out, finish, error=str(msg["refusal"]))
        if finish == "content_filter":
            return _rec(rid, "refused", text, inp, out, finish)
        if finish == "length":
            return _rec(rid, "truncated", text, inp, out, finish)
        return _rec(rid, "ok", text, inp, out, finish)

    # /v1/responses
    text_parts, refusal = [], None
    for item in body.get("output") or []:
        if item.get("type") == "message":
            for c in item.get("content") or []:
                if c.get("type") == "output_text":
                    text_parts.append(c.get("text", ""))
                elif c.get("type") == "refusal":
                    refusal = c.get("refusal")
    text = "".join(text_parts)
    usage = body.get("usage") or {}
    inp, out = usage.get("input_tokens"), usage.get("output_tokens")
    status = body.get("status")
    reason = (body.get("incomplete_details") or {}).get("reason")
    finish = reason or status
    if refusal:
        return _rec(rid, "refused", text, inp, out, finish, error=str(refusal))
    if status == "incomplete":
        return _rec(rid, "truncated" if reason == "max_output_tokens" else "refused", text, inp, out, finish)
    if status in ("failed", "cancelled"):
        return _rec(rid, "error", text, inp, out, finish, error=str((body.get("error") or {}).get("message", status)))
    return _rec(rid, "ok", text, inp, out, finish)


def parse_anthropic(line: dict[str, Any]) -> dict[str, Any]:
    rid = str(line.get("custom_id"))
    res = line.get("result") or {}
    typ = res.get("type")
    if typ != "succeeded":
        e = res.get("error") or {}
        inner = e.get("error") if isinstance(e, dict) else None
        msg = (inner or {}).get("message") if isinstance(inner, dict) else None
        return _rec(rid, "error", error=f"{typ}: {msg}" if msg else str(typ))
    m = res.get("message") or {}
    text = _join_text(m.get("content") or [])
    stop = m.get("stop_reason")
    usage = m.get("usage") or {}
    inp, out = usage.get("input_tokens"), usage.get("output_tokens")
    if stop == "max_tokens":
        return _rec(rid, "truncated", text, inp, out, stop)
    if stop == "refusal":
        return _rec(rid, "refused", text, inp, out, stop)
    return _rec(rid, "ok", text, inp, out, stop)


def parse_gemini(line: dict[str, Any]) -> dict[str, Any]:
    rid = line.get("key")
    if rid is None and isinstance(line.get("metadata"), dict):
        rid = line["metadata"].get("key")
    rid = str(rid)
    if line.get("error") or line.get("status"):
        e = line.get("error") or line.get("status")
        msg = e.get("message") if isinstance(e, dict) else str(e)
        code = e.get("code") if isinstance(e, dict) else None
        return _rec(rid, "error", error=f"{code}: {msg}" if code else str(msg))
    resp = line.get("response") or {}
    usage = resp.get("usageMetadata") or {}
    inp, out = usage.get("promptTokenCount"), usage.get("candidatesTokenCount")
    block = (resp.get("promptFeedback") or {}).get("blockReason")
    cands = resp.get("candidates") or []
    if block or not cands:
        return _rec(rid, "refused", None, inp, out, block or "no_candidates", error=f"blocked: {block}" if block else "no candidates")
    c = cands[0]
    parts = (c.get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought"))
    fin = c.get("finishReason")
    if fin == "MAX_TOKENS":
        return _rec(rid, "truncated", text, inp, out, fin)
    if fin in ("SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"):
        return _rec(rid, "refused", text, inp, out, fin)
    return _rec(rid, "ok", text, inp, out, fin)


PARSERS = {"openai": parse_openai, "anthropic": parse_anthropic, "gemini": parse_gemini}


def detect_provider(lines: list[dict[str, Any]]) -> str | None:
    for ln in lines:
        if "result" in ln and "custom_id" in ln:
            return "anthropic"
        if "key" in ln or "metadata" in ln:
            return "gemini"
        if "custom_id" in ln and ("response" in ln or "error" in ln):
            return "openai"
    return None


def collect(cfg: Config, input_rows: list[dict[str, Any]], result_lines: list[dict[str, Any]],
            error_lines: list[dict[str, Any]] | None = None) -> CollectResult:
    ids = row_ids(cfg, input_rows)
    by_id = dict(zip(ids, input_rows))
    parse = PARSERS[cfg.provider]
    got: dict[str, dict[str, Any]] = {}
    unknown: list[str] = []
    for ln in list(result_lines) + list(error_lines or []):
        rec = parse(ln)
        if rec["id"] not in by_id:
            unknown.append(rec["id"])
            continue
        got[rec["id"]] = rec

    out_rows, retry = [], []
    for rid in ids:
        rec = got.get(rid) or _rec(rid, "missing", error="no result returned for this id")
        merged = dict(by_id[rid])
        merged["request_id"] = rid
        for k, v in rec.items():
            if k == "id":
                continue
            key = k if k not in merged else f"result_{k}"
            merged[key] = v
        out_rows.append(merged)
        if rec["status"] in RETRYABLE_STATUSES:
            retry.append(by_id[rid])
    return CollectResult(rows=out_rows, retry_rows=retry, unknown_ids=unknown)
