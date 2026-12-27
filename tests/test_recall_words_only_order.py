"""With the word search alone, a good match of an old chat keeps its place on the page of the model's own lcm_recall call."""

import json
import re
import time
from types import SimpleNamespace

import pytest

from hermes_lcm import evidence_compiler, evidence_pack, recall_session, retrieval_core, tools
from hermes_lcm.__init__ import _make_wrapped_handler, _preanswer_recall
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.mcp_reader import StoreReader
from hermes_lcm.retrieval_core import fuse_candidates
from hermes_lcm.rollup_periods import RollupCalendar
from tests.test_adaptive_retrieval import _identity, _requirements
from tests.test_lcm_recall import (  # noqa: F401 - recall_engine is a fixture
    CURRENT,
    MockProvider,
    _add_summary,
    _seed_chunk_vectors,
    _seed_summary_vectors,
    recall_engine,
)

QUESTION = "At how many degrees does the kiln fire?"
FACT = "The kiln has to fire at 1240 degrees."
OLD = time.time() - 120 * 86400  # one moment for the rows and the date they show: a run can pass midnight
K = retrieval_core._LCM_RECALL_WORDS_ONLY_RRF_K


@pytest.fixture
def engine(tmp_path):
    """120 days old: a fact, the best match, and twenty weaker ones. Of today: twelve remarks that share one word."""
    made = LCMEngine(config=LCMConfig(
        database_path=str(tmp_path / "lcm.db"), embeddings_enabled=False, adaptive_retrieval_enabled=True))
    made._store.append("older", {"role": "user", "content": FACT}, conversation_id="older")
    for number in range(20):
        made._store.append(f"older-{number}", {"role": "user", "content": f"The kiln did not fire on day {number}."})
    made._store.connection.execute("UPDATE messages SET timestamp = ?", (OLD,))
    made._store.connection.commit()
    for number in range(12):
        made._store.append(f"today-{number}", {"role": "user", "content": f"kiln remark number {number}"})
    made.on_session_start("now", conversation_id="now", context_length=200_000)
    yield made
    made.shutdown()


@pytest.fixture
def constants(monkeypatch):
    """Every RRF constant used while the test runs."""
    used, real = [], retrieval_core.rrf_fuse

    def fuse(arms, *, k, **kwargs):
        used.append(k)
        return real(arms, k=k, **kwargs)

    monkeypatch.setattr(retrieval_core, "rrf_fuse", fuse)
    monkeypatch.setattr(tools, "rrf_fuse", fuse)
    return used


def own_call(engine, **args):
    result = json.loads(engine.handle_tool_call("lcm_recall", {"query": QUESTION, **args}))
    assert "error" not in result and not result.get("timeout"), result
    return result


def texts(result):
    return [hit["snippet"].replace(">>>", "").replace("<<<", "") for hit in result["hits"]]


@pytest.mark.parametrize("detail", ["snippets", "answer_ready"])
def test_the_best_match_of_an_old_chat_is_on_the_page(engine, constants, detail):
    asked = json.loads(tools.lcm_recall({"query": QUESTION, "detail": detail}, engine=engine))
    # With 60 age is worth 61 places: every remark of today stands above every old hit, whatever it says.
    assert constants == [60] and len(asked["hits"]) == 8
    assert all(hit["session_id"].startswith("today") for hit in asked["hits"])

    hits = own_call(engine, detail=detail)["hits"]

    assert constants == [60, K] and hits[0]["session_id"] == "older"
    assert hits[0]["score"] == round(0.5 / (K + 1) * 0.5, 6)  # weight / (constant + place), and the floor for age


def test_a_recent_match_still_passes_an_older_one_near_it(engine):
    engine._store.append("today", {"role": "user", "content": "The kiln did not fire today."})
    hits = own_call(engine)["hits"]
    assert [hit["session_id"] for hit in hits[:2]] == ["today", "older"]  # the fact matches better


def test_the_registered_tool_counts_as_the_model_asking(engine, constants):
    assert texts(json.loads(_make_wrapped_handler("lcm_recall", engine)({"query": QUESTION})))[0] == FACT
    assert constants == [K]


def test_the_read_only_mcp_server_counts_as_the_model_asking(engine, constants):
    text, failed = StoreReader(engine._store.db_path, engine._hermes_home, config=engine._config).call(
        "lcm_recall", {"query": QUESTION})
    assert not failed and texts(json.loads(text))[0] == FACT and constants == [K]
    assert dates(json.loads(text)["hits"][0]) == DAY


DAY = {"stored": time.strftime("%Y-%m-%d", time.gmtime(OLD))}


def dates(hit):
    return {key: hit[key] for key in ("stored", "event_time") if key in hit}


@pytest.mark.parametrize("detail", ["snippets", "answer_ready"])
def test_a_hit_without_an_event_date_says_when_it_was_stored(engine, detail):
    plain = json.loads(tools.lcm_recall({"query": QUESTION, "detail": detail}, engine=engine))
    assert not any(map(dates, plain["hits"]))  # what LCM asks for itself stays as it was
    assert dates(own_call(engine, detail=detail)["hits"][0]) == DAY

    engine._store.connection.execute("UPDATE messages SET observed_at = 1782000000 WHERE session_id = 'older'")
    engine._store.connection.commit()
    assert dates(own_call(engine, detail=detail)["hits"][0]) == {"event_time": "2026-06-21T00:00:00Z"}


def bare(encoded):
    return re.sub(r', "stored": "\d{4}-\d\d-\d\d"', "", encoded)


@pytest.fixture
def frozen(engine, monkeypatch):
    """One clock and one constant, so that the stored dates are all that can differ between the two calls."""
    now = time.time()
    monkeypatch.setattr(tools, "time", SimpleNamespace(time=lambda: now, monotonic=time.monotonic))
    monkeypatch.setattr(tools, "_LCM_RECALL_WORDS_ONLY_RRF_K", 60)
    engine._store.append("öfen", {"role": "user", "content": "The kiln did fire: Öfen müssen glühen."})
    return engine


@pytest.mark.parametrize("hide_copies", ["off", "all"])
@pytest.mark.parametrize("detail", ["snippets", "answer_ready"])
def test_the_stored_dates_are_all_that_changes_and_stay_under_the_size_limit(frozen, monkeypatch, detail, hide_copies):
    frozen._config.recall_hide_copies = hide_copies
    monkeypatch.setattr(tools, "_LCM_RECALL_RESPONSE_CHAR_CAP", 9_999)  # the answer prints it: keep four digits
    args = {"query": QUESTION, "detail": detail}
    plain = tools.lcm_recall(args, engine=frozen)

    def counted(answer):  # snippets count a \uXXXX code for a letter that is sent as itself
        return len(json.dumps(json.loads(answer), ensure_ascii=detail == "snippets"))

    full = counted(frozen.handle_tool_call("lcm_recall", args))
    for cap in (full, full - 1, full - 100, len(plain)):
        monkeypatch.setattr(tools, "_LCM_RECALL_RESPONSE_CHAR_CAP", cap)
        own = frozen.handle_tool_call("lcm_recall", args)
        assert len(own) <= counted(own) <= cap and own.count('"stored"') == 8 - (full - cap + 23) // 24
        assert json.loads(bare(own))["hits"] == json.loads(plain)["hits"]


def test_a_session_delivered_whole_says_when_its_rows_were_stored_while_there_is_room(frozen, monkeypatch):
    frozen._config.recall_delivery_unit = "session"
    args = {"query": QUESTION}
    plain, full = tools.lcm_recall(args, engine=frozen), frozen.handle_tool_call("lcm_recall", args)
    assert all(dates(hit).keys() == {"stored"} for hit in json.loads(full)["hits"])
    for budget, some in ((len(full), 8), (len(full) - 1, 1), (len(plain), 0)):
        monkeypatch.setattr(recall_session, "CHAR_BUDGET", budget)
        own = json.loads(frozen.handle_tool_call("lcm_recall", args))
        raw = json.dumps(own, ensure_ascii=False)
        assert len(raw) <= budget and own["provenance"]["delivery"]["response_chars"] == len(raw)
        assert own["provenance"]["delivery"]["truncated"] is False
        assert some <= sum("stored" in hit for hit in own["hits"]) <= some * 8
        assert json.loads(bare(raw))["hits"] == json.loads(plain)["hits"]

    frozen._store.connection.execute("UPDATE messages SET observed_at = 1782000000")
    frozen._store.connection.commit()
    assert all(dates(hit).keys() == {"event_time"} for hit in own_call(frozen)["hits"])


def test_a_summary_and_a_failed_look_at_the_event_date_say_when_they_were_stored(recall_engine, monkeypatch):  # noqa: F811
    node = _add_summary(recall_engine, FACT, session_id="older", created_at=OLD)
    _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0])])
    recall_engine._store.append("older", {"role": "user", "content": "The kiln did not fire."})
    monkeypatch.setattr(tools, "resolve_provider", lambda *a, **k: MockProvider())
    monkeypatch.setattr(tools, "_lcm_recall_event_time_rows", lambda *a, **k: ({}, "read_error"))
    with tools._log_dispatched_recall_timing():
        result = json.loads(tools.lcm_recall({"query": QUESTION}, engine=recall_engine))
    found = {hit["kind"]: dates(hit) for hit in result["hits"]}
    assert found == {"summary": DAY, "message_excerpt": {"stored": time.strftime("%Y-%m-%d", time.gmtime())}}
    assert result["event_time_unavailable_reason"] == "read_error"


@pytest.mark.parametrize("timestamp", [None, 0, 100, "soon", float("inf"), 1.8e12])
def test_a_stored_time_that_is_no_date_gives_no_field(timestamp):
    assert tools._lcm_recall_stored_date({"timestamp": timestamp}) == {}
    assert tools._lcm_recall_stored_date({"timestamp": timestamp}, RollupCalendar("Asia/Bangkok", True)) == {}


def test_the_last_moment_of_utc_has_a_date_in_utc_only():
    last = {"timestamp": 253_402_300_799}
    assert tools._lcm_recall_stored_date(last) == {"stored": "9999-12-31"}
    assert tools._lcm_recall_stored_date(last, RollupCalendar("Asia/Bangkok", True)) == {}


@pytest.mark.parametrize("room, dated", [(0, 0), (23, 0), (24, 1), (49, 2), (999, 3)])
def test_the_stored_dates_take_only_the_room_that_is_left(monkeypatch, room, dated):
    encoded = json.dumps({"hits": [{"timestamp": 1.0e9, "snippet": "öfen"}] * 3}, ensure_ascii=False)
    monkeypatch.setattr(tools, "_LCM_RECALL_RESPONSE_CHAR_CAP", len(encoded) + room)
    longer = tools._lcm_recall_with_stored_dates(encoded, ensure_ascii=False)
    assert len(longer) <= len(encoded) + room
    assert [dates(hit) for hit in json.loads(longer)["hits"]] == [{"stored": "2001-09-09"}] * dated + [{}] * (3 - dated)
    assert longer.replace(', "stored": "2001-09-09"', "") == encoded


def unasked_memory(engine, monkeypatch):
    monkeypatch.setattr(engine, "_proactive_recall_eligible", lambda: True)
    return engine._build_proactive_recall_message([{"role": "user", "content": QUESTION}], "user", set())


def before_the_answer(engine, monkeypatch):
    return _preanswer_recall(engine, {"query": QUESTION})


def searches(question, *, retrieve, **kwargs):
    return {"found": json.loads(retrieve({"query": QUESTION}))["total_results"]}


def pack(engine, monkeypatch):
    monkeypatch.setattr(evidence_pack, "build_evidence_pack", searches)
    return tools.lcm_evidence_pack({"question": QUESTION}, engine=engine)


def compile_auto(engine, monkeypatch):
    return tools.lcm_compile_evidence({"mode": "auto", "question": "How many kiln repairs did I complete?"}, engine=engine)


def compile_proposal(engine, monkeypatch):
    monkeypatch.setattr(evidence_compiler, "compile_evidence", searches)
    return tools.lcm_compile_evidence({"question": QUESTION}, engine=engine)


def retrieve(engine, monkeypatch):
    started = json.loads(engine.handle_tool_call("lcm_retrieve", {
        "action": "start", "question": QUESTION, "identity": _identity(conversation_id="now"),
        "requirements": _requirements()}))
    assert "retrieval_id" in started, started
    return engine.handle_tool_call("lcm_retrieve", {
        "action": "search", "retrieval_id": started["retrieval_id"], "missing_slot": "visits",
        "tool": "lcm_recall", "tool_args": {"query": QUESTION}})


def direct(engine, monkeypatch):
    return tools.lcm_recall({"query": QUESTION}, engine=engine)


@pytest.mark.parametrize(
    "caller", [unasked_memory, before_the_answer, pack, compile_auto, compile_proposal, retrieve, direct],
    ids=lambda caller: caller.__name__)
def test_every_other_caller_keeps_the_constant_of_60(engine, monkeypatch, constants, caller):
    answer = caller(engine, monkeypatch)
    assert set(constants) == {60}, answer


def test_lcm_grep_keeps_its_own_constant(recall_engine, monkeypatch, constants):  # noqa: F811
    node = _add_summary(recall_engine, FACT, session_id=CURRENT, created_at=1)
    _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0])])
    monkeypatch.setattr(tools, "resolve_provider", lambda *a, **k: MockProvider())
    found = tools.lcm_grep({"query": "kiln", "mode": "hybrid"}, engine=recall_engine)
    assert json.loads(found)["results"], found
    assert constants == [tools._LCM_GREP_RRF_K] == [60]


def test_two_lists_keep_the_constant_of_60(recall_engine, monkeypatch, constants):  # noqa: F811
    old = recall_engine._store.append("older", {"role": "user", "content": FACT})
    _seed_chunk_vectors(recall_engine, [(old, 0, 0, 5, [1.0, 0.0])])
    monkeypatch.setattr(tools, "resolve_provider", lambda *a, **k: MockProvider())
    with tools._log_dispatched_recall_timing():  # as engine.handle_tool_call does for the model's own call
        result = json.loads(tools.lcm_recall({"query": QUESTION}, engine=recall_engine))
    assert result["provenance"]["arms_run"] == ["fts", "chunk"] and constants == [60]


def test_a_failed_search_by_meaning_leaves_the_words_alone(recall_engine, monkeypatch, constants):  # noqa: F811
    old = recall_engine._store.append("older", {"role": "user", "content": FACT})
    _seed_chunk_vectors(recall_engine, [(old, 0, 0, 5, [1.0, 0.0])])

    def fail(*args, **kwargs):
        raise RuntimeError("provider down")

    monkeypatch.setattr(tools, "resolve_provider", fail)
    with tools._log_dispatched_recall_timing():  # as engine.handle_tool_call does for the model's own call
        result = json.loads(tools.lcm_recall({"query": QUESTION}, engine=recall_engine))
    assert result["provenance"]["arms_run"] == ["fts"] and result["hits"] and constants == [K]


@pytest.mark.parametrize("arm", ["summary", "chunk"])
def test_a_lone_list_by_meaning_keeps_the_constant_of_60(constants, arm):
    hit = {"kind": "message_excerpt", "store_id": 1, "timestamp": 1}
    fuse_candidates({"fts": [], arm: [hit]}, None, words_only_k=K)
    assert constants == [60]


def test_settings_a_person_set_still_win(engine):
    def old(**args):
        return next((hit["score"] for hit in own_call(engine, **args)["hits"] if hit["session_id"] == "older"), None)

    quiet = old()
    engine._config.recall_arm_weights = {"fts": 1.0}
    assert own_call(engine)["provenance"]["arm_weights"] == {"fts": 1.0}
    assert old() == pytest.approx(2 * quiet, abs=2e-6)

    engine._config.recall_recency_floor = 1.0  # no age at all: the best match stands first
    assert texts(own_call(engine))[0] == FACT and old() == round(1 / (K + 1), 6)
    engine._config.recall_recency_floor = 0.0  # 120 days halve four times
    assert old() is None

    engine._config.recall_recency_floor = 0.5
    engine._store.append("now", {"role": "user", "content": "The kiln has to fire at noon."}, conversation_id="now")
    here = [next(hit["score"] for hit in own_call(engine, scope_bias=bias)["hits"] if hit["session_id"] == "now")
            for bias in (0.0, 1.0)]
    assert here[1] == pytest.approx(2 * here[0], abs=2e-6)


def test_a_hit_that_shows_its_event_date_takes_no_room_from_the_next(monkeypatch):
    encoded = json.dumps({"hits": [{"timestamp": 1.0e9, "event_time": "2001-09-01T00:00:00Z"}, {"timestamp": 1.0e9}, {"timestamp": 1.0e9}]})
    monkeypatch.setattr(tools, "_LCM_RECALL_RESPONSE_CHAR_CAP", len(encoded) + 24)
    hits = json.loads(tools._lcm_recall_with_stored_dates(encoded, ensure_ascii=True))["hits"]
    assert ["stored" in hit for hit in hits] == [False, True, False]
