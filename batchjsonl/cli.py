"""Command line: batchjsonl prepare | collect | init."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

from . import __version__
from .collect import collect, detect_provider
from .config import PROVIDERS, ConfigError, from_dict, load_config
from .prepare import PrepareError, prepare
from .rows import read_jsonl, read_rows, write_jsonl

SAMPLE_CONFIG = """# batchjsonl config
provider = "openai"        # openai | anthropic | gemini
model = "gpt-4o-mini"
# api = "chat"             # OpenAI only: "chat" or "responses"
system = "Classify the review as positive or negative. Reply with one word."
prompt = "Review: {text}"  # {column} placeholders are filled from each input row
id_field = "id"            # row field used as the request id (default: id; else row-1, row-2, ...)
temperature = 0
max_tokens = 16            # required for anthropic
# [extra]                  # extra keys merged into each request body
# response_format = { type = "json_object" }
"""


def _config(args: argparse.Namespace):
    if args.config:
        cfg = load_config(args.config)
    elif args.provider and args.model:
        cfg = from_dict({"provider": args.provider, "model": args.model})
    else:
        raise ConfigError("pass --config FILE, or both --provider and --model")
    if args.provider and args.config:
        cfg = replace(cfg, provider=args.provider)
    if args.model and args.config:
        cfg = replace(cfg, model=args.model)
    return cfg


def _write_table(path: str, rows: list[dict]) -> None:
    if path.endswith(".csv"):
        cols: list[str] = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v) for k, v in r.items()})
    else:
        write_jsonl(path, rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="batchjsonl", description="Build and read LLM batch files for OpenAI, Anthropic and Gemini from one config.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="rows (CSV/JSONL/JSON) + config -> provider batch request file")
    p.add_argument("rows")
    p.add_argument("-c", "--config")
    p.add_argument("--provider", choices=PROVIDERS, help="override the config's provider")
    p.add_argument("--model", help="override the config's model")
    p.add_argument("-o", "--out", required=True)

    c = sub.add_parser("collect", help="provider results + original rows -> one normalized table (+ retry rows)")
    c.add_argument("results")
    c.add_argument("--rows", required=True, help="the same rows file given to prepare")
    c.add_argument("--errors", help="OpenAI error file (error_file_id), if any")
    c.add_argument("-c", "--config")
    c.add_argument("--provider", choices=PROVIDERS, help="override; default from config or auto-detected")
    c.add_argument("--model")
    c.add_argument("-o", "--out", required=True, help=".jsonl or .csv")
    c.add_argument("--retry", help="write the input rows whose result was error/missing, ready for prepare")

    i = sub.add_parser("init", help="write a sample batchjsonl.toml")
    i.add_argument("path", nargs="?", default="batchjsonl.toml")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "init":
            if Path(args.path).exists():
                print(f"{args.path} already exists", file=sys.stderr)
                return 1
            Path(args.path).write_text(SAMPLE_CONFIG, encoding="utf-8")
            print(f"wrote {args.path}")
            return 0

        if args.cmd == "collect" and not args.config and not (args.provider and args.model):
            detected = detect_provider(read_jsonl(args.results))
            if not detected:
                raise ConfigError("could not detect the provider from the results; pass --config or --provider")
            cfg = from_dict({"provider": args.provider or detected, "model": args.model or "unknown"})
        else:
            cfg = _config(args)
        rows = read_rows(args.rows)
        if args.cmd == "prepare":
            reqs = prepare(cfg, rows)
            write_jsonl(args.out, reqs)
            print(f"wrote {len(reqs)} {cfg.provider} requests to {args.out}")
            return 0

        results = read_jsonl(args.results)
        if not args.config and not args.provider:
            detected = detect_provider(results)
            if detected and detected != cfg.provider:
                cfg = replace(cfg, provider=detected)
        errors = read_jsonl(args.errors) if args.errors else None
        res = collect(cfg, rows, results, errors)
        _write_table(args.out, res.rows)
        if args.retry:
            write_jsonl(args.retry, res.retry_rows)
        counts = ", ".join(f"{k}={v}" for k, v in sorted(res.counts().items()))
        print(f"{len(res.rows)} rows ({counts}) -> {args.out}")
        if args.retry:
            print(f"{len(res.retry_rows)} rows to retry -> {args.retry}")
        if res.unknown_ids:
            print(f"warning: {len(res.unknown_ids)} result id(s) not in the rows file: {', '.join(res.unknown_ids[:5])}", file=sys.stderr)
        return 0
    except (ConfigError, PrepareError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
