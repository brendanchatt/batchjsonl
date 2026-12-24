import json
import subprocess
import sys
from pathlib import Path

import pytest

from batchjsonl import ConfigError, PrepareError, collect, from_dict, load_config, prepare
from batchjsonl.rows import read_jsonl, read_rows

ROOT = Path(__file__).resolve().parents[1]

ROWS = [
    {"id": "r1", "text": "Loved it"},
    {"id": "r2", "text": "Broken on arrival"},
    {"id": "r3", "text": "Fine I guess"},
]


def cfg(provider, **kw):
    d = {"provider": provider, "model": "m", "system": "Be terse.", "prompt": "Review: {text}", "max_tokens": 16, "temperature": 0}
    d.update(kw)
    return from_dict(d)


def test_prepare_openai_chat():
    out = prepare(cfg("openai"), ROWS)
    assert out[0] == {
        "custom_id": "r1", "method": "POST", "url": "/v1/chat/completions",
        "body": {"model": "m", "messages": [{"role": "system", "content": "Be terse."},
                                            {"role": "user", "content": "Review: Loved it"}],
                 "max_tokens": 16, "temperature": 0},
    }


def test_prepare_openai_responses():
    out = prepare(cfg("openai", api="responses"), ROWS[:1])
    assert out[0]["url"] == "/v1/responses"
    assert out[0]["body"]["input"] == [{"role": "user", "content": "Review: Loved it"}]
    assert out[0]["body"]["instructions"] == "Be terse."
    assert out[0]["body"]["max_output_tokens"] == 16


def test_prepare_anthropic():
    out = prepare(cfg("anthropic"), ROWS[:1])
    assert out[0] == {"custom_id": "r1", "params": {"model": "m", "max_tokens": 16,
                      "messages": [{"role": "user", "content": "Review: Loved it"}],
                      "system": "Be terse.", "temperature": 0}}


def test_prepare_gemini():
    out = prepare(cfg("gemini"), ROWS[:1])
    assert out[0] == {"key": "r1", "request": {
        "contents": [{"role": "user", "parts": [{"text": "Review: Loved it"}]}],
        "systemInstruction": {"parts": [{"text": "Be terse."}]},
        "generationConfig": {"temperature": 0, "maxOutputTokens": 16}}}


def test_same_rows_all_providers_share_ids():
    ids = []
    for p in ("openai", "anthropic", "gemini"):
        ids.append([r.get("custom_id", r.get("key")) for r in prepare(cfg(p), ROWS)])
    assert ids[0] == ids[1] == ids[2] == ["r1", "r2", "r3"]


def test_generated_ids_and_duplicates_and_anthropic_id_rules():
    rows = [{"text": "a"}, {"text": "b"}]
    assert [r["custom_id"] for r in prepare(cfg("openai"), rows)] == ["row-1", "row-2"]
    with pytest.raises(PrepareError, match="duplicate"):
        prepare(cfg("openai"), [{"id": "x"}, {"id": "x"}])
    with pytest.raises(PrepareError, match="Anthropic"):
        prepare(cfg("anthropic"), [{"id": "bad id!"}])


def test_missing_template_field():
    with pytest.raises(PrepareError, match="no field"):
        prepare(cfg("openai", prompt="{missing}"), ROWS)


def test_row_messages_passthrough():
    rows = [{"id": "a", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}, {"role": "user", "content": "again"}]}]
    out = prepare(cfg("gemini"), rows)
    assert [c["role"] for c in out[0]["request"]["contents"]] == ["user", "model", "user"]


def test_config_validation(tmp_path):
    with pytest.raises(ConfigError, match="unknown"):
        from_dict({"provider": "openai", "model": "m", "temprature": 1})
    with pytest.raises(ConfigError, match="max_tokens"):
        from_dict({"provider": "anthropic", "model": "m"})
    with pytest.raises(ConfigError, match="provider"):
        from_dict({"provider": "cohere", "model": "m"})
    p = tmp_path / "c.toml"
    p.write_text('provider = "gemini"\nmodel = "g"\nprompt = "{q}"\n')
    assert load_config(p).prompt == "{q}"


def test_read_rows_formats(tmp_path):
    (tmp_path / "a.csv").write_text("id,text\nr1,hi\n")
    (tmp_path / "a.jsonl").write_text('{"id": "r1", "text": "hi"}\n\n"plain"\n')
    (tmp_path / "a.json").write_text('[{"id": "r1", "text": "hi"}]')
    assert read_rows(tmp_path / "a.csv") == [{"id": "r1", "text": "hi"}]
    assert read_rows(tmp_path / "a.jsonl") == [{"id": "r1", "text": "hi"}, {"prompt": "plain"}]
    assert read_rows(tmp_path / "a.json") == [{"id": "r1", "text": "hi"}]


OPENAI_CHAT = [
    {"id": "b1", "custom_id": "r2", "response": {"status_code": 200, "body": {"choices": [{"message": {"role": "assistant", "content": "negative"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 20, "completion_tokens": 1}}}, "error": None},
    {"id": "b2", "custom_id": "r1", "response": {"status_code": 200, "body": {"choices": [{"message": {"role": "assistant", "content": "posit"}, "finish_reason": "length"}], "usage": {"prompt_tokens": 18, "completion_tokens": 16}}}, "error": None},
]
OPENAI_ERR = [
    {"id": "b3", "custom_id": "r3", "response": {"status_code": 400, "body": {"error": {"message": "bad request"}}}, "error": None},
]


def test_collect_openai_chat_joins_by_id_out_of_order():
    res = collect(cfg("openai"), ROWS, OPENAI_CHAT, OPENAI_ERR)
    by = {r["request_id"]: r for r in res.rows}
    assert [r["request_id"] for r in res.rows] == ["r1", "r2", "r3"]  # input order, not result order
    assert by["r1"]["status"] == "truncated" and by["r1"]["result_text"] == "posit"
    assert by["r2"]["status"] == "ok" and by["r2"]["result_text"] == "negative" and by["r2"]["input_tokens"] == 20
    assert by["r3"]["status"] == "error" and "bad request" in by["r3"]["error"]
    assert by["r2"]["result_text"] != by["r1"]["result_text"]
    assert res.retry_rows == [ROWS[2]]


def test_collect_missing_and_unknown():
    res = collect(cfg("openai"), ROWS, OPENAI_CHAT[:1] + [{"custom_id": "zzz", "response": None, "error": {"message": "x"}}])
    by = {r["request_id"]: r for r in res.rows}
    assert by["r1"]["status"] == "missing" and by["r3"]["status"] == "missing"
    assert res.unknown_ids == ["zzz"]
    assert [r["id"] for r in res.retry_rows] == ["r1", "r3"]


def test_collect_openai_responses():
    lines = [
        {"custom_id": "r1", "response": {"status_code": 200, "body": {"status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": "blue"}]}], "usage": {"input_tokens": 5, "output_tokens": 1}}}, "error": None},
        {"custom_id": "r2", "response": {"status_code": 200, "body": {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}, "output": [{"type": "message", "content": [{"type": "output_text", "text": "gre"}]}]}}, "error": None},
        {"custom_id": "r3", "response": None, "error": {"code": "batch_expired", "message": "expired"}},
    ]
    by = {r["request_id"]: r for r in collect(cfg("openai", api="responses"), ROWS, lines).rows}
    assert (by["r1"]["status"], by["r1"]["result_text"]) == ("ok", "blue")
    assert by["r2"]["status"] == "truncated"
    assert by["r3"]["status"] == "error"


def test_collect_anthropic():
    lines = [
        {"custom_id": "r1", "result": {"type": "succeeded", "message": {"content": [{"type": "text", "text": "positive"}], "stop_reason": "end_turn", "usage": {"input_tokens": 11, "output_tokens": 2}}}},
        {"custom_id": "r2", "result": {"type": "succeeded", "message": {"content": [{"type": "text", "text": "neg"}], "stop_reason": "max_tokens", "usage": {"input_tokens": 11, "output_tokens": 16}}}},
        {"custom_id": "r3", "result": {"type": "errored", "error": {"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}}}},
    ]
    by = {r["request_id"]: r for r in collect(cfg("anthropic"), ROWS, lines).rows}
    assert (by["r1"]["status"], by["r1"]["result_text"], by["r1"]["output_tokens"]) == ("ok", "positive", 2)
    assert by["r2"]["status"] == "truncated"
    assert by["r3"]["status"] == "error" and "bad" in by["r3"]["error"]


def test_collect_anthropic_expired():
    lines = [{"custom_id": "r1", "result": {"type": "expired"}}]
    res = collect(cfg("anthropic"), ROWS[:1], lines)
    assert res.rows[0]["status"] == "error" and res.retry_rows == ROWS[:1]


def test_collect_gemini():
    lines = [
        {"key": "r1", "response": {"candidates": [{"content": {"parts": [{"text": "thinking...", "thought": True}, {"text": "positive"}]}, "finishReason": "STOP"}], "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 1}}},
        {"metadata": {"key": "r2"}, "response": {"candidates": [{"content": {"parts": [{"text": "neg"}]}, "finishReason": "MAX_TOKENS"}]}},
        {"key": "r3", "response": {"promptFeedback": {"blockReason": "SAFETY"}, "candidates": []}},
    ]
    by = {r["request_id"]: r for r in collect(cfg("gemini"), ROWS, lines).rows}
    assert (by["r1"]["status"], by["r1"]["result_text"]) == ("ok", "positive")
    assert by["r2"]["status"] == "truncated"
    assert by["r3"]["status"] == "refused"


def run_cli(*args):
    return subprocess.run([sys.executable, "-m", "batchjsonl", *args], cwd=ROOT, capture_output=True, text=True)


def test_cli_roundtrip_switch_provider(tmp_path):
    rows = tmp_path / "reviews.csv"
    rows.write_text("id,text\nr1,Loved it\nr2,Broken on arrival\nr3,Fine I guess\n")
    conf = tmp_path / "batchjsonl.toml"
    conf.write_text('provider = "openai"\nmodel = "gpt-4o-mini"\nsystem = "Be terse."\nprompt = "Review: {text}"\nmax_tokens = 16\n')
    out = tmp_path / "batch.jsonl"
    r = run_cli("prepare", str(rows), "-c", str(conf), "-o", str(out))
    assert r.returncode == 0, r.stderr
    assert len(read_jsonl(out)) == 3

    # same config, different provider
    out2 = tmp_path / "batch_anthropic.jsonl"
    r = run_cli("prepare", str(rows), "-c", str(conf), "--provider", "anthropic", "--model", "claude", "-o", str(out2))
    assert r.returncode == 0, r.stderr
    reqs = read_jsonl(out2)
    assert reqs[0]["params"]["model"] == "claude" and "custom_id" in reqs[0]

    results = tmp_path / "results.jsonl"
    results.write_text("\n".join(json.dumps(x) for x in OPENAI_CHAT) + "\n")
    errors = tmp_path / "errors.jsonl"
    errors.write_text(json.dumps(OPENAI_ERR[0]) + "\n")
    joined = tmp_path / "joined.csv"
    retry = tmp_path / "retry.jsonl"
    r = run_cli("collect", str(results), "--rows", str(rows), "--errors", str(errors), "-c", str(conf), "-o", str(joined), "--retry", str(retry))
    assert r.returncode == 0, r.stderr
    assert "ok=1" in r.stdout and "truncated=1" in r.stdout and "error=1" in r.stdout
    text = joined.read_text()
    assert text.splitlines()[0].startswith("id,text,request_id,status")
    assert "Loved it" in text  # original input column kept beside the model output
    assert len(read_jsonl(retry)) == 1 and read_jsonl(retry)[0]["id"] == "r3"

    # collect without config: provider auto-detected
    joined2 = tmp_path / "joined2.jsonl"
    r = run_cli("collect", str(results), "--rows", str(rows), "-o", str(joined2))
    assert r.returncode == 0, r.stderr
    assert read_jsonl(joined2)[1]["status"] == "ok"


def test_cli_init_and_errors(tmp_path):
    p = tmp_path / "batchjsonl.toml"
    r = subprocess.run([sys.executable, "-m", "batchjsonl", "init", str(p)], capture_output=True, text=True)
    assert r.returncode == 0 and load_config(p).provider == "openai"
    r = run_cli("prepare", str(p), "-o", str(tmp_path / "x.jsonl"))
    assert r.returncode == 2 and "config" in r.stderr
