# batchjsonl

## The pain point

You have a table of rows to send through a batch API, which costs about half as much as normal calls. OpenAI, Anthropic, and Gemini each want that batch as a JSONL file, and each one wants a different layout. The results come back in a different layout too, in a different order, and they match your rows only by id.

So teams keep writing the same glue by hand, often once per provider: a script to build the request file, a script to join the results back onto the original rows, and a script to find the failed or missing rows and retry them.

## What this does instead

`batchjsonl` replaces those scripts with one config file. The config sets the provider, the model, and a prompt with `{column}` placeholders. One CSV, JSONL, or JSON list of rows becomes the request file for whichever provider you name. After the run, `collect` joins the results back in the original row order, marks truncated, refused, failed, and missing rows, and writes the rows to retry. Switching providers is one setting. It is offline, has zero dependencies, and needs Python 3.11+.

It does not call any API or need a key. It only writes the request file you upload and reads the result file you download.

## Quick start

```bash
pip install .            # local prototype; not published
batchjsonl init          # writes batchjsonl.toml
```

`batchjsonl.toml`:

```toml
provider = "openai"        # openai | anthropic | gemini
model = "gpt-4o-mini"
# api = "chat"             # OpenAI only: "chat" (/v1/chat/completions) or "responses" (/v1/responses)
system = "Classify the review as positive or negative. Reply with one word."
prompt = "Review: {text}"  # {column} placeholders are filled from each input row
id_field = "id"            # default "id"; rows without one get row-1, row-2, ...
temperature = 0
max_tokens = 16            # required for anthropic
# [extra]                  # extra keys merged into each request body
# response_format = { type = "json_object" }
```

`reviews.csv`:

```csv
id,text
r1,Loved it
r2,Broken on arrival
r3,Fine I guess
```

Build the request file:

```bash
batchjsonl prepare reviews.csv -c batchjsonl.toml -o batch_input.jsonl
```

Switch provider without touching the rows or the prompt:

```bash
batchjsonl prepare reviews.csv -c batchjsonl.toml --provider anthropic --model claude-haiku-4-5 -o batch_input.jsonl
```

Upload `batch_input.jsonl` with the provider's batch API, wait, download the results. Then join them back:

```bash
batchjsonl collect results.jsonl --rows reviews.csv -c batchjsonl.toml --errors errors.jsonl \
    -o joined.csv --retry retry.jsonl
```

`joined.csv` keeps every input column and adds `request_id`, `status`, `text` (the model output; named `result_text` if the input already has a `text` column), token counts, `finish_reason` and `error`, in the input order. `retry.jsonl` holds the original input rows whose result was an error or never came back, ready to feed to `prepare` again.

## Statuses

| status | meaning |
| --- | --- |
| `ok` | finished normally with text |
| `truncated` | hit the output limit (OpenAI `finish_reason: length` / `incomplete`, Anthropic `stop_reason: max_tokens`, Gemini `MAX_TOKENS`) |
| `refused` | refusal, content filter, or Gemini safety block (including HTTP 200 with no candidates) |
| `error` | provider error, expired, canceled, or empty response |
| `missing` | submitted id with no result |

Truncated and refused rows are **not** counted as `ok`, because they often come back as HTTP 200 with unusable text.

## Python API

```python
from batchjsonl import load_config, prepare, collect
from batchjsonl.rows import read_rows, read_jsonl

cfg = load_config("batchjsonl.toml")
requests = prepare(cfg, read_rows("reviews.csv"))          # list of provider request objects
result = collect(cfg, read_rows("reviews.csv"), read_jsonl("results.jsonl"))
result.rows, result.retry_rows, result.counts()
```

## Formats written and read

- **OpenAI**: `{"custom_id", "method": "POST", "url": "/v1/chat/completions" | "/v1/responses", "body"}`; results `{"custom_id", "response": {"status_code", "body"}, "error"}`, plus the separate error file.
- **Anthropic**: `{"custom_id", "params": {...}}`; results `{"custom_id", "result": {"type": "succeeded" | "errored" | "expired" | "canceled", ...}}`. Ids must match `^[a-zA-Z0-9_-]{1,64}$`; prepare checks this.
- **Gemini**: `{"key", "request": {"contents", ...}}`; results `{"key" | "metadata": {"key"}, "response" | "error"}`.

Rows can also carry a `messages` list to send multi-turn input instead of the prompt template.

## Limits

- Text-only chat requests. Embeddings, images and tools are not handled (use `[extra]` for extra body keys).
- Gemini result layout is based on its docs and can vary by SDK version; the parser accepts `key` or `metadata.key`.
- Prototype, not published.

## Tests

```bash
python -m pytest -q
```
