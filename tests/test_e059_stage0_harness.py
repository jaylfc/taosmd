"""E-059 Stage 0 harness: sampling flags, --question-ids, loop detection and
the deterministic screen-id lists.

Every HTTP call goes to a fake client. Nothing here touches retrieval.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCOMO = REPO_ROOT / "benchmarks" / "locomo_runner.py"
LONGMEMEVAL = REPO_ROOT / "benchmarks" / "longmemeval_runner.py"
READER_URL = "http://reader.invalid:30180"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def locomo():
    return _load(LOCOMO, "locomo_runner_e059")


@pytest.fixture(scope="module")
def lme():
    return _load(LONGMEMEVAL, "longmemeval_runner_e059")


class _Resp:
    status_code = 200

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": "beagle"}, "finish_reason": "stop"}]}


class _Client:
    def __init__(self):
        self.calls = []

    async def post(self, url, json=None, headers=None, **kw):
        self.calls.append({"url": url, "json": json, "headers": headers})
        return _Resp()


def _answer(reader):
    import asyncio

    client = _Client()
    asyncio.run(reader.answer(client, "q"))
    return client.calls[0]["json"]


LOC_OPENAI = [
    "--llm-backend", "openai", "--llm-server-url", READER_URL, "--model", "qwen4",
    "--context", "product", "--reader-ctx-tokens", "100000", "--no-inline-judge",
]
LME_OPENAI = [
    "--limit", "1", "--llm", "--out", "/tmp/e059_out.json", "--context", "product",
    "--reader-ctx-tokens", "100000", "--llm-backend", "openai",
    "--llm-server-url", READER_URL, "--model", "qwen4",
]

SAMPLING = [
    "--top-p", "0.95", "--top-k", "20", "--min-p", "0.05",
    "--presence-penalty", "1.5", "--repetition-penalty", "1.0",
]
SAMPLING_VALUES = {
    "top_p": 0.95, "top_k": 20, "min_p": 0.05,
    "presence_penalty": 1.5, "repetition_penalty": 1.0,
}


def _locomo_reader(mod, extra=()):
    args = mod._build_parser().parse_args(["--dataset", "x", "--conversations", "1",
                                           *LOC_OPENAI, *extra])
    return mod._check_reader_args(args, product=True)


def _lme_reader(mod, extra=()):
    args = mod.build_parser().parse_args([*LME_OPENAI, *extra])
    return mod._check_reader_args(args, "product", True)


# -- 1. sampling fields ------------------------------------------------------

@pytest.mark.parametrize("which", ["locomo", "lme"])
def test_sampling_fields_are_sent_only_when_set(locomo, lme, which):
    mod = locomo if which == "locomo" else lme
    reader = _locomo_reader(mod, SAMPLING) if which == "locomo" else _lme_reader(mod, SAMPLING)
    payload = _answer(reader)
    for key, value in SAMPLING_VALUES.items():
        assert payload[key] == value, key


@pytest.mark.parametrize("which", ["locomo", "lme"])
def test_unset_sampling_leaves_the_payload_byte_identical(locomo, lme, which):
    mod = locomo if which == "locomo" else lme
    reader = _locomo_reader(mod) if which == "locomo" else _lme_reader(mod)
    payload = _answer(reader)
    for key in SAMPLING_VALUES:
        assert key not in payload
    assert list(payload) == ["model", "messages", "temperature", "stream"]


@pytest.mark.parametrize("which", ["locomo", "lme"])
def test_sampling_values_are_recorded_in_provenance(locomo, lme, which):
    mod = locomo if which == "locomo" else lme
    reader = _locomo_reader(mod, SAMPLING) if which == "locomo" else _lme_reader(mod, SAMPLING)
    prov = reader.provenance()
    for key, value in SAMPLING_VALUES.items():
        assert prov[key] == value, key


@pytest.mark.parametrize("which", ["locomo", "lme"])
def test_unset_sampling_is_absent_from_provenance(locomo, lme, which):
    mod = locomo if which == "locomo" else lme
    reader = _locomo_reader(mod) if which == "locomo" else _lme_reader(mod)
    for key in SAMPLING_VALUES:
        assert key not in reader.provenance()


def test_sampling_flags_are_refused_on_other_backends(locomo, lme):
    loc_args = locomo._build_parser().parse_args(["--dataset", "x", "--top-p", "0.9"])
    with pytest.raises(SystemExit) as exc:
        locomo._check_reader_args(loc_args, product=False)
    assert exc.value.code == 2

    lme_args = lme.build_parser().parse_args(["--limit", "1", "--top-k", "20"])
    with pytest.raises(SystemExit) as exc:
        lme._check_reader_args(lme_args, "legacy", False)
    assert exc.value.code == 2


# -- 1b. sampling: partial set records only the set keys ---------------------

@pytest.mark.parametrize("which", ["locomo", "lme"])
def test_partial_sampling_records_only_the_set_keys(locomo, lme, which):
    mod = locomo if which == "locomo" else lme
    reader = (_locomo_reader(mod, ["--top-p", "0.7"]) if which == "locomo"
              else _lme_reader(mod, ["--top-p", "0.7"]))
    payload = _answer(reader)
    assert payload["top_p"] == 0.7
    for key in ("top_k", "min_p", "presence_penalty", "repetition_penalty"):
        assert key not in payload, key
    prov = reader.provenance()
    assert prov["top_p"] == 0.7
    for key in ("top_k", "min_p", "presence_penalty", "repetition_penalty"):
        assert key not in prov, key


# -- 2. --question-ids -------------------------------------------------------

def _conv(conv_id, n):
    return {
        "sample_id": conv_id,
        "conversation": {},
        "qa": [{"question": f"q{conv_id}-{i}", "answer": "a", "category": 1,
                "evidence": []} for i in range(n)],
    }


def test_locomo_question_ids_run_in_file_order_and_refuse_unknown(locomo):
    conversations = [_conv("c1", 2), _conv("c2", 3)]
    ids = ["c2:2", "c2:0", "c1:0"]
    selected = locomo.select_questions(conversations, ids)
    assert [conv["sample_id"] for conv, _ in selected] == ["c2", "c1"]
    assert [qa["question"] for _, qas in selected for qa in qas] == [
        "qc2-2", "qc2-0", "qc1-0",
    ]
    with pytest.raises(ValueError):
        locomo.select_questions(conversations, ["c1:9"])


def test_locomo_runner_fails_loudly_on_an_unknown_question_id(locomo, tmp_path, capsys):
    ds = tmp_path / "ds.json"
    ds.write_text(json.dumps([_conv("c1", 1)]))
    ids = tmp_path / "ids.txt"
    ids.write_text("c1:0\nnope:0\n")
    args = locomo._build_parser().parse_args([
        "--dataset", str(ds), "--conversations", "1", "--context", "product",
        "--reader-ctx-tokens", "100000", "--question-ids", str(ids), "--out",
        str(tmp_path / "out.json"),
    ])
    import asyncio
    rc = asyncio.run(locomo.run(args))
    assert rc == 2
    assert "nope:0" in capsys.readouterr().err


def test_longmemeval_question_ids_run_in_file_order_and_refuse_unknown(lme):
    dataset = [{"question_id": "q1", "question": "one"},
               {"question_id": "q2", "question": "two"},
               {"question_id": "q3", "question": "three"}]
    assert [q["question_id"] for q in lme.select_question_ids(dataset, ["q3", "q1"])] == ["q3", "q1"]
    with pytest.raises(ValueError):
        lme.select_question_ids(dataset, ["q3", "nope"])


def test_longmemeval_runner_fails_loudly_on_an_unknown_question_id(lme, tmp_path, monkeypatch):
    ids = tmp_path / "ids.txt"
    ids.write_text("nope\n")
    monkeypatch.setattr(lme, "load_dataset", lambda: [{"question_id": "q1", "question": "one"}])
    args = lme.build_parser().parse_args([
        "--limit", "1", "--context", "product", "--reader-ctx-tokens", "100000",
        "--question-ids", str(ids), "--out", str(tmp_path / "out.json"),
    ])
    import asyncio
    with pytest.raises(SystemExit) as exc:
        asyncio.run(lme.run_benchmark(args=args))
    assert exc.value.code == 2


def test_locomo_select_questions_refuses_duplicate_question_ids(locomo):
    conversations = [_conv("c1", 2), _conv("c2", 3)]
    with pytest.raises(ValueError) as exc:
        locomo.select_questions(conversations, ["c1:0", "c1:0", "c2:1"])
    err = str(exc.value)
    assert "duplicate" in err
    assert "c1:0" in err


def test_locomo_select_questions_names_outside_slice_id(locomo):
    slice_conversations = [_conv("c1", 2), _conv("c2", 3)]
    full = [_conv("c1", 4), _conv("c2", 5)]
    # c2:4 exists in the full dataset but not in the two-conversation slice.
    with pytest.raises(ValueError) as exc:
        locomo.select_questions(slice_conversations, ["c2:4"],
                                all_conversations=full)
    err = str(exc.value)
    assert "outside the --conversations slice" in err
    assert "c2:4" in err
    assert "not in the dataset" not in err

    # In-range ids still select when the full dataset is passed.
    selected = locomo.select_questions(slice_conversations, ["c2:2", "c1:0"],
                                       all_conversations=full)
    assert [qa["question"] for _, qas in selected for qa in qas] == [
        "qc2-2", "qc1-0",
    ]


def test_locomo_runner_refuses_duplicate_question_ids(locomo, tmp_path, capsys):
    ds = tmp_path / "ds.json"
    ds.write_text(json.dumps([_conv("c1", 2)]))
    ids = tmp_path / "ids.txt"
    ids.write_text("c1:0\nc1:0\n")
    args = locomo._build_parser().parse_args([
        "--dataset", str(ds), "--conversations", "1", "--context", "product",
        "--reader-ctx-tokens", "100000", "--question-ids", str(ids), "--out",
        str(tmp_path / "out.json"),
    ])
    import asyncio
    rc = asyncio.run(locomo.run(args))
    assert rc == 2
    err = capsys.readouterr().err
    assert "duplicate" in err
    assert "c1:0" in err


def test_longmemeval_select_question_ids_refuses_duplicate_question_ids(lme):
    dataset = [{"question_id": "q1", "question": "one"},
               {"question_id": "q2", "question": "two"}]
    with pytest.raises(ValueError) as exc:
        lme.select_question_ids(dataset, ["q1", "q1"])
    err = str(exc.value)
    assert "duplicate" in err
    assert "q1" in err


def test_locomo_duplicate_id_message_lists_all_with_count(locomo):
    """12 distinct duplicated ids: the message must list every one (uncapped)
    and print the total count."""
    conversations = [_conv(f"c{i}", 1) for i in range(1, 13)]
    ids = []
    for i in range(1, 13):
        ids.extend([f"c{i}:0", f"c{i}:0"])
    with pytest.raises(ValueError) as exc:
        locomo.select_questions(conversations, ids)
    err = str(exc.value)
    assert "12 duplicate ids" in err, err
    for i in range(1, 13):
        assert f"c{i}:0" in err, err


def test_longmemeval_duplicate_id_message_lists_all_with_count(lme):
    """12 distinct duplicated ids: the message must list every one (uncapped)
    and print the total count."""
    dataset = [{"question_id": f"d{i}", "question": f"q{i}"} for i in range(1, 13)]
    ids = []
    for i in range(1, 13):
        ids.extend([f"d{i}", f"d{i}"])
    with pytest.raises(ValueError) as exc:
        lme.select_question_ids(dataset, ids)
    err = str(exc.value)
    assert "12 duplicate ids" in err, err
    for i in range(1, 13):
        assert f"d{i}" in err, err


def test_longmemeval_runner_refuses_duplicate_question_ids(lme, tmp_path, monkeypatch, capsys):
    ids = tmp_path / "ids.txt"
    ids.write_text("q1\nq1\n")
    monkeypatch.setattr(lme, "load_dataset", lambda: [{"question_id": "q1", "question": "one"}])
    args = lme.build_parser().parse_args([
        "--limit", "1", "--context", "product", "--reader-ctx-tokens", "100000",
        "--question-ids", str(ids), "--out", str(tmp_path / "out.json"),
    ])
    import asyncio
    with pytest.raises(SystemExit) as exc:
        asyncio.run(lme.run_benchmark(args=args))
    assert exc.value.code == 2
    assert "q1" in capsys.readouterr().err


# -- 3. loop detection -------------------------------------------------------

def test_a_twenty_token_sequence_repeated_five_times_is_a_loop():
    from benchmarks import openai_reader

    block = " ".join(f"w{i}" for i in range(20))
    assert openai_reader.is_repetition_loop(" ".join([block] * 5)) is True
    assert openai_reader.is_repetition_loop(" ".join([block] * 4)) is False


def test_a_repeating_tail_is_a_loop_only_when_finish_reason_is_length():
    from benchmarks import openai_reader

    block = " ".join(f"t{i}" for i in range(10))
    text = f"{block} {block}"
    assert openai_reader.is_repetition_loop(text, finish_reason="length") is True
    assert openai_reader.is_repetition_loop(text, finish_reason="stop") is False
    assert openai_reader.is_repetition_loop("a plain short answer") is False


def test_summarize_reports_the_loop_rate():
    from benchmarks import openai_reader

    block = " ".join(f"w{i}" for i in range(20))
    loop = " ".join([block] * 5)
    answers = ["beagle", loop, "a plain answer", loop]
    metas = [{"finish_reason": "stop"} for _ in answers]
    summary = openai_reader.summarize(answers, metas)
    assert summary["loop_answers"] == 2
    assert summary["loop_rate"] == 0.5


# -- 4. deterministic screen-id lists ---------------------------------------

def _rows():
    rows = []
    for stratum, count in (("a", 40), ("b", 30), ("c", 20), ("d", 10)):
        for i in range(count):
            rows.append((f"{stratum}{i:03d}", stratum))
    return rows


def test_stratified_ids_are_deterministic_for_a_fixed_seed():
    from benchmarks import e059_screen_ids

    first = e059_screen_ids.stratified_ids(_rows(), 60, seed=7)
    second = e059_screen_ids.stratified_ids(_rows(), 60, seed=7)
    assert first == second
    assert len(first) == 60
    assert len(set(first)) == 60


def test_stratified_ids_honour_the_minimum_per_stratum():
    from benchmarks import e059_screen_ids

    chosen = e059_screen_ids.stratified_ids(_rows(), 60, seed=7)
    per = {}
    for qid in chosen:
        per[qid[0]] = per.get(qid[0], 0) + 1
    assert all(count >= 5 for count in per.values()), per


def test_locomo_question_id_is_stable():
    from benchmarks import e059_screen_ids

    conv = {"sample_id": "conv-1", "qa": []}
    assert e059_screen_ids.locomo_question_id(conv, 3) == "conv-1:3"


def test_allocate_refuses_n_below_per_stratum_minimum_sum():
    from benchmarks import e059_screen_ids

    counts = {"a": 40, "b": 30, "c": 20, "d": 10}
    with pytest.raises(ValueError) as exc:
        e059_screen_ids.allocate(counts, 19)
    err = str(exc.value)
    assert "19" in err and "20" in err

    # At the floor the allocation still works and keeps every stratum at the
    # minimum.
    alloc = e059_screen_ids.allocate(counts, 20)
    assert sum(alloc.values()) == 20
    assert all(v >= 5 for v in alloc.values())
