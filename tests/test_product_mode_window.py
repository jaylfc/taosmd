"""Product mode never lets the server cut a prompt: the window is checked before
the run, and a prompt that still does not fit is refused and recorded."""

from __future__ import annotations

import pytest

from benchmarks.product_context import is_prompt_overflow, reader_window
from tests import test_locomo_product_mode as lo
from tests import test_longmemeval_product_mode as lme
from tests.test_locomo_product_mode import mod as locomo  # noqa: F401
from tests.test_longmemeval_product_mode import mod as longmemeval  # noqa: F401

# As llama-server words it; Ollama passes the text on.
TOO_LONG = ('{"error":{"code":400,"message":"the request exceeds the available context size",'
            '"type":"exceed_context_size_error"}}')


class _Refusal:
    status_code = 400
    text = TOO_LONG

    def raise_for_status(self):
        raise RuntimeError("HTTP 400")

    def json(self):
        return {}


@pytest.mark.parametrize("args,expected", [
    ((100_000, None, None), (15_000, 115_000)),   # grows with the budget
    ((10_000, None, None), (1536, 11_536)),       # never under the minimum
    ((50_000, 500, None), (500, 50_500)),         # an explicit overhead is kept
    ((100_000, None, 110_000), (10_000, 110_000)),
])
def test_window(args, expected):
    assert reader_window(*args) == expected


@pytest.mark.parametrize("args", [
    (100_000, None, 50_000), (100_000, None, 100_500), (100_000, 20_000, 110_000)])
def test_window_that_cannot_hold_the_budget_is_refused(args):
    with pytest.raises(ValueError, match="does not fit"):
        reader_window(*args)


@pytest.mark.parametrize("status,body,expected", [
    (400, TOO_LONG, True),
    (400, "the prompt is longer than the context length currently available to the model", True),
    (400, "the input length exceeds the context length", True),
    (200, TOO_LONG, False),
    (404, "model not found", False),
    (500, "llama runner process has terminated", False),
])
def test_overflow_replies(status, body, expected):
    assert is_prompt_overflow(status, body) is expected


# --- LoCoMo ------------------------------------------------------------------


def _refuse(monkeypatch):
    async def post(self, url, json=None, **kw):
        lo._Client.posts.append(json)
        return _Refusal()
    monkeypatch.setattr(lo._Client, "post", post)


@pytest.mark.parametrize("extra", [(), ("--llm-backend", "llama-server")])
def test_locomo_records_a_refused_prompt(locomo, monkeypatch, tmp_path, extra):  # noqa: F811
    _refuse(monkeypatch)
    _, doc = lo._run(locomo, monkeypatch, tmp_path, extra)
    row = doc["results"][0]
    assert row["overflow"] is True and row["predicted"] == "" and row["judge"] == 0.0
    assert doc["meta"]["overflow_count"] == 1
    assert len(lo._Client.posts) == 1, "no second call, and no separate counting call"


def test_locomo_asks_for_refusal_and_reserves_the_answer(locomo, monkeypatch, tmp_path):  # noqa: F811
    async def post(self, url, json=None, **kw):
        lo._Client.posts.append(json)
        return lo._Resp({"response": "beagle", "prompt_eval_count": 9876})
    monkeypatch.setattr(lo._Client, "post", post)
    _, doc = lo._run(locomo, monkeypatch, tmp_path)
    sent = lo._Client.posts[0]
    assert sent["truncate"] is False
    assert sent["options"]["num_predict"] == 100
    assert doc["results"][0]["prompt_tokens"] == 9876 and doc["results"][0]["overflow"] is False
    meta = doc["meta"]
    assert (meta["reader_num_ctx"], meta["max_prompt_tokens"], meta["overflow_count"]) == (115_000, 9876, 0)
    assert meta["num_predict"] == 100


@pytest.mark.parametrize("extra,expected", [
    (("--num-predict", "40"), 40), (("--thinking-mode",), None)])
def test_locomo_answer_cap_can_be_set_and_spares_thinking(locomo, monkeypatch, tmp_path, extra, expected):  # noqa: F811
    _, doc = lo._run(locomo, monkeypatch, tmp_path, extra)
    assert lo._Client.posts[0]["options"].get("num_predict") == expected
    assert doc["meta"]["num_predict"] == expected


@pytest.mark.parametrize("extra", [
    ("--reader-num-ctx", "50000"),
    ("--reader-num-ctx", "120000", "--llm-backend", "llama-server")])
def test_locomo_refuses_a_window_it_cannot_use(locomo, monkeypatch, tmp_path, extra, capsys):  # noqa: F811
    with pytest.raises(FileNotFoundError):  # no result file: the run never started
        lo._run(locomo, monkeypatch, tmp_path, extra)
    assert "--reader-num-ctx" in capsys.readouterr().err and lo._Client.posts == []


# --- LongMemEval ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_longmemeval_records_a_refused_prompt_and_fails_the_run(longmemeval, monkeypatch, tmp_path):  # noqa: F811
    import json

    class Full(lme._Client):
        async def post(self, url, json=None, timeout=30):
            self.posts.append(json)
            return _Refusal()

    client = Full()
    with pytest.raises(SystemExit) as exc:
        await lme._run(longmemeval, monkeypatch, tmp_path, client)
    assert exc.value.code == 1
    doc = json.loads((tmp_path / "out.json").read_text())
    product = doc["results"][0]["product"]
    assert product["overflow"] is True and "does not fit num_ctx 115000" in product["answer_error"]
    assert doc["overflow_count"] == 1 and doc["answer_failures"] == 1
    assert len(client.posts) == 1 and client.posts[0]["truncate"] is False


@pytest.mark.asyncio
async def test_longmemeval_uses_the_exact_window(longmemeval, monkeypatch, tmp_path):  # noqa: F811
    client = lme._Client()
    doc = await lme._run(longmemeval, monkeypatch, tmp_path, client, reader_num_ctx=110_000)
    assert client.posts[0]["options"]["num_ctx"] == 110_000 == doc["reader_num_ctx"]
    assert doc["overflow_count"] == 0


@pytest.mark.asyncio
async def test_longmemeval_refuses_a_window_that_is_too_small(longmemeval, tmp_path, capsys):  # noqa: F811
    with pytest.raises(SystemExit) as exc:
        await longmemeval.run_benchmark(args=lme._args(tmp_path, reader_num_ctx=50_000))
    assert exc.value.code == 2 and "does not fit" in capsys.readouterr().err
