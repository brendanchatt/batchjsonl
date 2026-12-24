"""Read input rows from JSONL, a JSON array, or CSV."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable


def read_rows(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    suffix = p.suffix.lower()
    if suffix == ".csv":
        return [dict(r) for r in csv.DictReader(text.splitlines())]
    if suffix == ".json":
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"{p}: JSON input must be an array of objects")
        return [_as_row(x, p) for x in data]
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        if line.strip():
            try:
                out.append(_as_row(json.loads(line), p))
            except json.JSONDecodeError as e:
                raise ValueError(f"{p}:{n}: invalid JSON: {e}") from e
    return out


def _as_row(x: Any, p: Path) -> dict[str, Any]:
    if isinstance(x, str):
        return {"prompt": x}
    if isinstance(x, dict):
        return dict(x)
    raise ValueError(f"{p}: each row must be an object or a string")


def write_jsonl(path: str | Path, items: Iterable[dict[str, Any]]) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    out = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{n}: invalid JSON: {e}") from e
                if isinstance(obj, dict):
                    out.append(obj)
    return out
