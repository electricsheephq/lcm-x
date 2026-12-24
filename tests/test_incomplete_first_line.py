"""A search that was cut off says so in the first key of its answer."""

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_lcm.vector_store as vector_store
from hermes_lcm import day_sources, evidence_pack, recall_session, recent, schemas, tools
from hermes_lcm.dag import SummaryDAG
from hermes_lcm.embedding_provider import HttpResponse, OpenAICompatibleProvider, VoyageError
from hermes_lcm.engine import LCMEngine
from hermes_lcm.vector_store import KNNResult
from tests.test_adaptive_retrieval import _engine, _start
from tests.test_embedding_search_modes import semantic_engine  # noqa: F401 - shared pytest fixture
from tests.test_lcm_recall import (  # noqa: F401 - shared pytest fixture
    MockProvider, _add_summary, _seed_chunk_vectors, _seed_summary_vectors, recall_engine,
)
from tests.test_recent_by_day import (  # noqa: F401 - shared pytest fixtures
    DAY, _leaf, _raw, _raw_batch, _read, _ready, reader, timed_reader,
)

QUERY = "kanban migration"
NOTHING = "nothing was searched to the end; no result here does not mean there is none. Ask once more."
MISSING = " A missing result does not mean there is none."
WORDS, SUMMARIES, MESSAGES = (
    "the search by words", "the search by meaning over summaries", "the search by meaning over messages")
ONLY_SUMMARIES = f"only {SUMMARIES} finished; {WORDS} and {MESSAGES} were cut off.{MISSING}"
ONLY_WORDS = ("only the search by words finished; the search by meaning over summaries and the search by meaning over "
              "messages were cut off. A missing result does not mean there is none.")
NO_WORDS = f"only {SUMMARIES} and {MESSAGES} finished; {WORDS} was cut off.{MISSING}"
NO_SUMMARIES = f"only {WORDS} and {MESSAGES} finished; {SUMMARIES} was cut off.{MISSING}"
NO_MESSAGES = f"only {WORDS} and {SUMMARIES} finished; {MESSAGES} was cut off.{MISSING}"
GREP_WORDS = f"only {WORDS} finished; {SUMMARIES} was cut off.{MISSING}"
RECORDED = Path(__file__).parent / "fixtures" / "complete_answers_93102b6f.json"


def _first(raw, sentence):
    """The key leads the text the agent reads, and the answer still parses."""
    assert raw.startswith(('{"incomplete": "', '{"incomplete":"'))
    payload = json.loads(raw)
    assert next(iter(payload)) == "incomplete"
    assert payload["incomplete"] == sentence
    return payload


@pytest.fixture
def case(recall_engine, monkeypatch):  # noqa: F811 - pytest fixture
    """Three searches that each finish with one hit; a test cuts the ones it names."""
    engine = recall_engine
    engine._disabled_tool_names = lambda: set()
    engine.handle_tool_call = LCMEngine.handle_tool_call.__get__(engine)
    engine._config.recall_query_timeout_s = 8.0
    engine._config.embedding_provider = "ollama"  # needs no key, so it counts as set up
    clock = [100.0]
    monkeypatch.setattr(tools.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(vector_store, "_monotonic", lambda: clock[0])
    monkeypatch.setattr(tools.time, "time", lambda: 1700000000)
    monkeypatch.setattr(tools, "_lcm_recall_has_usable_vector_corpus", lambda *a, **k: True)
    monkeypatch.setattr(tools, "resolve_provider", lambda _config: MockProvider())
    monkeypatch.setattr(tools, "_lcm_recall_catchup_reason", lambda *a, **k: None)
    word, message = (
        engine._store.append(f"session-{name}", {"role": "user", "content": f"{QUERY} {name}"})
        for name in ("word", "message")
    )
    node = _add_summary(engine, f"{QUERY} summary", session_id="session-s", created_at=1.0, source_ids=[word])

    def hit(store_id, name):
        return dict(kind="message_excerpt", store_id=store_id, session_id=f"session-{name}", role="user",
                    timestamp=1700000000, snippet=f"{QUERY} {name}", content_offset=0, from_current_session=False)

    summary = dict(kind="summary", node_id=node, session_id="session-s", timestamp=1.0,
                   snippet=f"{QUERY} summary", from_current_session=False)
    monkeypatch.setattr(tools, "_lcm_recall_fts_arm", lambda *a, **k: ([hit(word, "word")], None))
    monkeypatch.setattr(tools, "_lcm_recall_summary_arm", lambda *a, **k: ([summary], "full", 1, 1, [], None))
    monkeypatch.setattr(tools, "_lcm_recall_chunk_arm", lambda *a, **k: ([hit(message, "message")], "full", 1, 1))
    return SimpleNamespace(engine=engine, clock=clock, patch=monkeypatch)


def _expire(case, error=None):
    """The search uses the time it was given and ends without a result."""
    def arm(*args, deadline, **kwargs):
        case.clock[0] = deadline
        if error is not None:
            raise error
        return [], {"error": "deadline", "timeout": True}
    return arm


def _cut(case, *arms):
    if "fts" in arms:
        case.patch.setattr(tools, "_lcm_recall_fts_arm", _expire(case))
    for arm in ("summary", "chunk"):
        if arm in arms:
            case.patch.setattr(tools, f"_lcm_recall_{arm}_arm", _expire(case, TimeoutError()))


def _ask(case, **args):
    return case.engine.handle_tool_call("lcm_recall", {"query": QUERY, "limit": 5, **args})


@pytest.mark.parametrize(("arms", "sentence", "hits"), [
    (("fts", "summary", "chunk"), NOTHING, 0),
    (("fts", "chunk"), ONLY_SUMMARIES, 1),
    (("summary", "chunk"), ONLY_WORDS, 1),
    (("fts",), NO_WORDS, 2),
    (("chunk",), NO_MESSAGES, 2),
])
def test_recall_names_what_was_and_was_not_searched(case, arms, sentence, hits):
    _cut(case, *arms)
    payload = _first(_ask(case), sentence)
    assert payload["total_results"] == len(payload["hits"]) == hits


def test_recall_out_of_time_before_the_searches_by_meaning(case):
    # Today this answer gives no reason at all: degraded is false.
    def words(*args, **kwargs):
        case.clock[0] = 108.0
        return [], None

    case.patch.setattr(tools, "_lcm_recall_fts_arm", words)
    payload = _first(_ask(case), ONLY_WORDS)
    assert payload["total_results"] == 0
    assert payload["degraded"] is False and "degraded_reason" not in payload


@pytest.mark.parametrize("error", [
    TimeoutError("slow"), VoyageError("server", "down"), RuntimeError("no connection"),
], ids=["no-answer", "refused", "failed"])
def test_recall_provider_that_fails_or_does_not_answer(case, error):
    def embed(*args, **kwargs):
        raise error

    case.patch.setattr(tools, "_lcm_grep_embed_query", embed)
    assert _first(_ask(case), ONLY_WORDS)["total_results"] == 1


def _search(engine, tool):
    args = {"query": QUERY} if tool == "recall" else {"query": QUERY, "mode": tool}
    return (tools.lcm_recall if tool == "recall" else tools.lcm_grep)(args, engine=engine)


def _seed_words_and_vectors(engine):
    config = engine._config
    engine._store.append("session-cur", {"role": "user", "content": QUERY})
    node = _add_summary(engine, "other words", session_id="session-cur", created_at=1.0)
    _seed_summary_vectors(engine, [(node, (1.0, 0.0))], provider=config.embedding_provider, model=config.embedding_model)


@pytest.mark.parametrize("tool", ["recall", "semantic", "hybrid"])
@pytest.mark.parametrize(("provider", "model"), [
    ("voyage", "voyage-3-large"), ("openai-compatible", "some-model"), ("openai-compatible", ""), ("nonesuch", "m"),
], ids=["voyage-no-key", "openai-no-key", "no-model", "unknown-provider"])
def test_provider_that_is_not_set_up_is_not_a_cut(recall_engine, monkeypatch, tool, provider, model):  # noqa: F811
    for key in ("VOYAGE_API_KEY", "LCM_EMBEDDING_API_KEY", "SILICONFLOW_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    config = recall_engine._config
    config.embedding_provider, config.embedding_model = provider, model or "some-model"
    config.embedding_base_url = "http://127.0.0.1:9/v1"
    _seed_words_and_vectors(recall_engine)
    config.embedding_model = model
    payload = json.loads(_search(recall_engine, tool))
    assert "incomplete" not in payload
    assert payload.get("degraded_reason") or "authentication failed" in payload["error"]


@pytest.mark.parametrize("tool", ["recall", "semantic", "hybrid"])
@pytest.mark.parametrize(("status", "cut"), [
    (401, False), (403, False), (404, False),
    # About one question (a text that is too long) or passing by itself, not about the setup.
    (400, True), (424, True), (429, True), (503, True),
])
def test_provider_that_refuses_is_not_a_cut_but_a_busy_one_is(recall_engine, monkeypatch, tool, status, cut):  # noqa: F811
    config = recall_engine._config
    config.embedding_provider, config.embedding_model = "openai-compatible", "some-model"
    config.embedding_base_url = "http://127.0.0.1:9/v1"
    monkeypatch.setenv("LCM_EMBEDDING_API_KEY", "test-key")
    _seed_words_and_vectors(recall_engine)
    provider = OpenAICompatibleProvider("some-model", base_url=config.embedding_base_url, sleeper=lambda _s: None,
                                        transport=lambda *a, **k: HttpResponse(status, {}, b"{}"))
    monkeypatch.setattr(tools, "resolve_provider", lambda _config: provider)
    # After two failures the provider is not asked for a while; the reason stays the first one.
    answers = [json.loads(_search(recall_engine, tool)) for _ in range(3)]
    assert "cooling down" in answers[2]["degraded_reason"]
    assert ["incomplete" in answer for answer in answers] == [cut] * 3


def test_recall_refused_voyage_key_is_not_a_cut(case):
    def embed(*args, task, **kwargs):
        if task in refused:
            raise VoyageError("auth", "Voyage 401", status_code=401)
        return [1.0, 0.0]

    case.patch.setattr(tools, "_lcm_grep_embed_query", embed)
    for refused in ({"summary"}, {"chunk"}):
        payload = json.loads(_ask(case))
        assert "incomplete" not in payload and "Voyage 401" in payload["degraded_reason"]


def test_recall_provider_fails_for_messages_only(case):
    def embed(*args, task, **kwargs):
        if task == "chunk":
            raise TimeoutError
        return [1.0, 0.0]

    case.patch.setattr(tools, "_lcm_grep_embed_query", embed)
    _first(_ask(case), NO_MESSAGES)


@pytest.mark.parametrize("total", [None, 14], ids=["exact", "prescreen"])
def test_recall_scan_stopped_by_the_time_limit(recall_engine, monkeypatch, total):  # noqa: F811
    # The scan returns what it has: no exception and no "timeout" in the answer.
    engine = recall_engine
    engine._store.append("session-b", {"role": "user", "content": QUERY})
    monkeypatch.setattr(tools, "resolve_provider", lambda _config: MockProvider())
    monkeypatch.setattr(tools, "run_knn", lambda *a, **k: KNNResult(coverage="bounded", scanned=5, total=total))
    monkeypatch.setattr(tools, "run_chunk_knn", lambda *a, **k: KNNResult(coverage="full"))
    payload = _first(tools.lcm_recall({"query": QUERY}, engine=engine), NO_SUMMARIES)
    assert payload["total_results"] == 1 and "timeout" not in payload


def test_recall_arm_that_breaks_or_finds_no_worker(case):
    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("interrupted")

    case.patch.setattr(tools, "_lcm_recall_summary_arm", broken)
    _first(_ask(case), NO_SUMMARIES)

    def busy(*args, **kwargs):
        raise tools._WorkerCapacityError("busy")

    case.patch.setattr(tools, "_lcm_recall_fts_arm", busy)
    _first(_ask(case, include="verbatim"), f"only {MESSAGES} finished; {WORDS} was cut off.{MISSING}")


def test_recall_exclusion_lookup_out_of_time(case):
    case.patch.setattr(tools, "_retrieval_candidate_session_ids", lambda *a, **k: ([], True))
    _first(_ask(case, exclude_current_session=True), ONLY_WORDS)


def test_recall_second_word_search_decides(case):
    runs = []

    def words(*args, deadline, **kwargs):
        runs.append(deadline)
        if len(runs) == 1:
            case.clock[0] = deadline
            return [], {"error": "deadline", "timeout": True}
        return [], None

    case.patch.setattr(tools, "_lcm_recall_fts_arm", words)
    case.patch.setattr(tools, "_lcm_recall_summary_arm", lambda *a, **k: ([], "full", 1, 1, [], None))
    case.patch.setattr(tools, "_lcm_recall_chunk_arm", lambda *a, **k: ([], "full", 1, 1))
    raw = _ask(case)
    assert len(runs) == 2
    assert "incomplete" not in json.loads(raw)


@pytest.mark.parametrize("state", ["off", "off_scope_timeout", "no_provider", "no_vectors", "row_cap", "one_kind",
                                   "nothing_left"])
def test_recall_without_a_cut_search_has_no_such_key(case, state):
    args = {}
    if state.startswith("off"):
        case.engine._config.embeddings_enabled = False
    if state == "off_scope_timeout":
        case.patch.setattr(tools, "_retrieval_candidate_session_ids", lambda *a, **k: ([], True))
    elif state == "no_provider":
        case.patch.setattr(tools, "_resolve_recall_provider", lambda *a, **k: None)
    elif state == "no_vectors":
        case.patch.setattr(tools, "_lcm_recall_summary_arm", lambda *a, **k: ([], "none", None, None, [], None))
        case.patch.setattr(tools, "_lcm_recall_chunk_arm", lambda *a, **k: ([], "none", None, None))
    elif state == "row_cap":
        case.engine._config.recall_scan_max_rows = 10
        case.patch.setattr(tools, "_lcm_recall_chunk_arm", lambda *a, **k: ([], "bounded", 10, 14))
    elif state == "one_kind":
        _cut(case, "chunk")
        args["include"] = "summaries"
    elif state == "nothing_left":
        case.patch.setattr(tools, "_retrieval_candidate_session_ids", lambda *a, **k: ([], False))
    assert "incomplete" not in json.loads(_ask(case, **args))


@pytest.mark.parametrize("detail", ["snippets", "answer_ready"])
@pytest.mark.parametrize("order", ["score", "time"])
def test_size_limit_keeps_the_key(case, detail, order):
    _cut(case, "chunk")
    case.engine._config.recall_delivery_order = order
    whole = _ask(case, detail=detail)
    cap = len(whole) - 300
    case.patch.setattr(tools, "_LCM_RECALL_RESPONSE_CHAR_CAP", cap)
    case.clock[0] = 100.0
    raw = _ask(case, detail=detail)
    payload = _first(raw, NO_MESSAGES)
    assert len(raw) <= cap
    assert payload["total_results"] < json.loads(whole)["total_results"]
    case.patch.setattr(tools, "_LCM_RECALL_RESPONSE_CHAR_CAP", 10)
    case.clock[0] = 100.0
    assert _first(_ask(case, detail=detail), NO_MESSAGES)["hits"] == []


@pytest.mark.parametrize("budget", [None, 10, "unstable"])
def test_session_delivery_keeps_the_key(case, budget):
    _cut(case, "fts")
    case.engine._config.recall_delivery_unit = "session"
    if budget == 10:
        case.patch.setattr(recall_session, "CHAR_BUDGET", 10)
    elif budget == "unstable":
        sizes = iter(range(10**6, 10**7))
        case.patch.setattr(recall_session.tokens, "count_tokens_with_encoder", lambda *a, **k: next(sizes))
    payload = _first(_ask(case), NO_WORDS)
    assert ("error" in payload) is (budget is not None)


def test_session_delivery_out_of_time_while_found_messages_are_read(case):
    case.engine._config.recall_delivery_unit = "session"
    chunk = tools._lcm_recall_chunk_arm

    def last(*args, deadline, **kwargs):
        case.clock[0] = deadline
        return chunk(*args, deadline=deadline, **kwargs)

    case.patch.setattr(tools, "_lcm_recall_chunk_arm", last)
    payload = _first(_ask(case), "only the search finished; the read of the messages it found was cut off." + MISSING)
    assert payload["timeout"] is True and payload["total_results"] == 0


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
@pytest.mark.parametrize("off", [True, False], ids=["words-only", "with-meaning"])
def test_grep_word_search_over_summaries_fails(semantic_engine, monkeypatch, mode, off):  # noqa: F811
    semantic_engine._config.embeddings_enabled = not off
    node = _add_summary(semantic_engine, f"{QUERY} summary", session_id="session-a", created_at=1.0)

    def broken(self, *args, **kwargs):
        raise sqlite3.OperationalError("interrupted")

    monkeypatch.setattr(SummaryDAG, "search", broken)
    monkeypatch.setattr(tools, "resolve_provider", lambda _config: MockProvider())
    monkeypatch.setattr(tools, "run_knn", lambda *a, **k: KNNResult([(str(node), 0.9, "summary")], coverage="full"))
    raw = tools.lcm_grep({"query": QUERY, "mode": mode}, engine=semantic_engine)
    if off:
        assert _first(raw, NOTHING)["total_results"] == 0
    elif mode == "hybrid":
        _first(raw, f"only {SUMMARIES} finished; {WORDS} was cut off.{MISSING}")
    else:
        assert "incomplete" not in json.loads(raw)  # the word search was not asked for


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_grep_out_of_time(semantic_engine, monkeypatch, mode):  # noqa: F811
    monkeypatch.setattr(tools, "_lcm_grep_semantic", lambda *a, **k: tools._lcm_grep_deadline_error(mode, "full_text"))
    monkeypatch.setattr(tools, "_lcm_grep_full_text_with_deadline",
                        lambda *a, **k: tools._lcm_grep_deadline_error(mode, "full_text"))
    payload = _first(tools.lcm_grep({"query": QUERY, "mode": mode}, engine=semantic_engine), NOTHING)
    assert payload["error"] == "lcm_grep request deadline exceeded"


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
@pytest.mark.parametrize("cause", ["provider", "embed", "scan", "empty_scan", "scan_error", "hydrate"])
def test_grep_search_by_meaning_cut_off(semantic_engine, monkeypatch, mode, cause):  # noqa: F811
    engine = semantic_engine
    engine._config.embedding_query_timeout_s = 30.0
    engine._store.append("session-a", {"role": "user", "content": QUERY})

    def fail(*args, **kwargs):
        raise TimeoutError("slow") if cause != "hydrate" else RuntimeError("failed")

    def resolve(_config):
        return fail() if cause == "provider" else MockProvider()

    if cause == "provider":
        monkeypatch.setattr(tools, "resolve_provider", lambda _config: (_ for _ in ()).throw(RuntimeError("down")))
    else:
        monkeypatch.setattr(tools, "resolve_provider", resolve)
    if cause == "embed":
        monkeypatch.setattr(tools, "_lcm_grep_embed_query", fail)
    node = _add_summary(engine, "other text", session_id="session-a", created_at=1.0)
    rows = [] if cause == "empty_scan" else [(str(node), 0.9, "summary")]
    scan = KNNResult(rows, coverage="full" if cause == "hydrate" else "bounded", scanned=1)
    monkeypatch.setattr(tools, "run_knn", fail if cause == "scan_error" else lambda *a, **k: scan)
    if cause == "hydrate":
        monkeypatch.setattr(tools, "hydrate_semantic_nodes", fail)
    raw = tools.lcm_grep({"query": QUERY, "mode": mode}, engine=engine)
    payload = _first(raw, NOTHING if (mode, cause) == ("semantic", "scan") else GREP_WORDS)
    assert payload["total_results"] >= 1
    assert not [key for key in payload if key.startswith("_")]


@pytest.mark.parametrize("cause", ["off", "role", "no_vectors", "window"])
@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_grep_without_a_cut_search_has_no_such_key(semantic_engine, monkeypatch, mode, cause):  # noqa: F811
    engine = semantic_engine
    engine._config.embeddings_enabled = cause != "off"
    node = _add_summary(engine, f"{QUERY} summary", session_id="session-a", created_at=1.0)
    monkeypatch.setattr(tools, "resolve_provider", lambda _config: MockProvider())
    scan = (KNNResult([(str(node), 0.9, "summary")], coverage="bounded", scanned=2000, total=9000)
            if cause == "window" else KNNResult(coverage="none"))
    monkeypatch.setattr(tools, "run_knn", lambda *a, **k: scan)
    args = {"query": QUERY, "mode": mode, **({"role": "user"} if cause == "role" else {})}
    payload = json.loads(tools.lcm_grep(args, engine=engine))
    assert "error" not in payload and "incomplete" not in payload


def test_recent_with_no_day_read(reader, monkeypatch):  # noqa: F811
    engine, _ = reader
    clock = [0.0]
    monkeypatch.setattr(recent, "monotonic", lambda: clock[0])
    legacy = recent._legacy_response

    def slow(*args, **kwargs):
        clock[0] = 1.0
        return legacy(*args, **kwargs)

    monkeypatch.setattr(recent, "_legacy_response", slow)
    _first(_read(engine, "3d")[0], NOTHING)


def _stop_after_one_day(monkeypatch):
    clock = [0.0]
    probe = recent._probe_recent_day

    def slow(*args, **kwargs):
        result = probe(*args, **kwargs)
        clock[0] = 1.0
        return result

    monkeypatch.setattr(recent, "monotonic", lambda: clock[0])
    monkeypatch.setattr(recent, "_probe_recent_day", slow)


def test_recent_names_the_days_that_were_cut_off(reader, monkeypatch):  # noqa: F811
    engine, _ = reader
    engine._config.event_time_dates = False
    _leaf(engine, DAY, "newest day")
    _stop_after_one_day(monkeypatch)
    payload = _first(_read(engine, "3d")[0], (
        "only the read of the messages of 2026-07-15 finished; the read of the messages from 2026-07-13 to "
        "2026-07-14 was cut off." + MISSING))
    assert payload["incomplete_reasons"] == ["deadline"]


def test_recent_day_that_was_only_sampled_is_not_called_searched(reader, monkeypatch):  # noqa: F811
    engine, _ = reader
    engine._config.event_time_dates = False
    _raw(engine, DAY)
    _stop_after_one_day(monkeypatch)
    probe = recent._probe_recent_day

    def sampled(*args, **kwargs):
        day = probe(*args, **kwargs)
        day.raw = recent.replace(day.raw, proof="sampled")
        return day

    monkeypatch.setattr(recent, "_probe_recent_day", sampled)
    _first(_read(engine, "3d")[0], NOTHING)


@pytest.mark.parametrize("event_time", [True, False])
@pytest.mark.parametrize(("sampled", "finished"), [
    ((0,), "from 2026-07-13 to 2026-07-14"), ((1,), "of 2 of the days from 2026-07-13 to 2026-07-15"),
])
def test_recent_names_the_days_read_beside_a_sampled_one(reader, monkeypatch, event_time, sampled, finished):  # noqa: F811
    engine, _ = reader
    engine._config.event_time_dates = event_time
    for offset in range(7):
        day = DAY - recent.timedelta(days=offset)
        if offset in sampled:
            _raw_batch(engine, day, day_sources._EXACT_MESSAGES_PER_SESSION + 10)
        else:
            _leaf(engine, day, f"day {offset}")
    clock, seen = [0.0], []
    name = "_guard_recent_day" if event_time else "_probe_recent_day"
    read = getattr(recent, name)

    def slow(*args, **kwargs):
        result = read(*args, **kwargs)
        seen.append(1)
        clock[0] = float(len(seen) >= 3)
        return result

    monkeypatch.setattr(recent, "monotonic", lambda: clock[0])
    monkeypatch.setattr(recent, name, slow)
    _first(_read(engine, "7d")[0], (
        f"only the read of the messages {finished} finished; the read of the messages from 2026-07-09 to "
        "2026-07-12 was cut off." + MISSING))


def test_recent_check_by_message_time_cut_off(reader, monkeypatch):  # noqa: F811
    # The answer says only "uncertain" here today, also for causes that are no cut.
    engine, _ = reader
    for offset in range(3):
        _leaf(engine, DAY - recent.timedelta(days=offset))
    guard, clock = recent._guard_recent_day, [0.0]

    def slow(*args):
        guard(*args)
        clock[0] = 1.0

    monkeypatch.setattr(recent, "monotonic", lambda: clock[0])
    monkeypatch.setattr(recent, "_guard_recent_day", slow)
    _first(_read(engine, "3d")[0], (
        "only the read of the messages of 2026-07-15 finished; the read of the messages from 2026-07-13 to "
        "2026-07-14 was cut off." + MISSING))


@pytest.mark.parametrize(("error", "code", "cut"), [
    ("no such column: observed_at", sqlite3.SQLITE_ERROR, False), ("database is locked", sqlite3.SQLITE_BUSY, True),
])
def test_recent_check_by_message_time_not_possible_is_not_a_cut(reader, monkeypatch, error, code, cut):  # noqa: F811
    engine, _ = reader
    _leaf(engine, DAY)

    def fail(*args):
        exc = sqlite3.OperationalError(error)
        exc.sqlite_errorcode = code
        raise exc

    monkeypatch.setattr(recent, "_guard_recent_day", fail)
    _, result = _read(engine, "today")
    assert result["incomplete_reasons"] == ["uncertain"]
    assert (result.get("incomplete") == NOTHING) is cut and ("incomplete" in result) is cut


def test_recent_lock_not_free_in_time(reader, monkeypatch):  # noqa: F811
    engine, _ = reader
    monkeypatch.setattr(engine._dag, "_db_lock", SimpleNamespace(acquire=lambda timeout: False))
    _first(_read(engine, "today")[0], NOTHING)


def test_recent_size_limit_keeps_the_key(reader, monkeypatch):  # noqa: F811
    engine, store = reader
    day = DAY - recent.timedelta(days=1)
    node, _ = _leaf(engine, day)
    _ready(store, day, node)
    with store.connection as conn:
        conn.execute("UPDATE lcm_rollups SET summary = ?", ('"x\n' * 9000,))
    clock = [0.0]
    legacy = recent._legacy_response

    def slow(*args, **kwargs):
        result = legacy(*args, **kwargs)
        clock[0] = 1.0
        return result

    monkeypatch.setattr(recent, "monotonic", lambda: clock[0])
    monkeypatch.setattr(recent, "_legacy_response", slow)
    raw, _ = _read(engine, "yesterday")  # also checks the size limit
    payload = _first(raw, (
        "only the read of the stored day, week and month summaries finished; the read of the messages of 2026-07-14 "
        "was cut off." + MISSING))
    assert payload["sections"][0]["content"].startswith("Tokens: 4") and payload["truncated"]


def test_recent_answer_that_does_not_fit_by_day_keeps_the_key(reader, monkeypatch):  # noqa: F811
    engine, _ = reader
    engine._config.event_time_dates = False
    _leaf(engine, DAY, "x" * 25_000)
    _stop_after_one_day(monkeypatch)
    monkeypatch.setattr(recent, "_fit_recent", lambda result, sections, now, limit, legacy, scope, raw, *a, **k: raw)
    assert _read(engine, "3d")[0].startswith(
        '{"incomplete": "only the read of the messages of 2026-07-15 finished')


def test_recent_window_longer_than_the_day_limit_is_not_a_cut(reader):  # noqa: F811
    engine, _ = reader
    _, result = _read(engine, "500d")
    assert "work_bound" in result["incomplete_reasons"] and "incomplete" not in result


def test_tools_that_ask_recall_pass_it_on(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    cut = json.dumps({"incomplete": ONLY_WORDS, "query": "q", "hits": [], "metrics": {}, "provenance": {}})
    answers = [cut]
    monkeypatch.setattr(tools, "lcm_recall", lambda *a, **k: answers[0])
    try:
        store_id = engine._store.append("session-a", {"role": "user", "content": "I visited Rome and Oslo"})
        ref = f"lcm:{store_id}:0-23"
        question = "How many cities did I visit?"
        calls = {
            "lcm_evidence_pack": {"question": question, "baseline_refs": [
                {"exact_ref": ref, "quote": "I visited Rome and Oslo"}], "budgets": {"max_retrieval_calls": 1}},
            "lcm_compile_evidence": {"question": question, "mode": "auto", "baseline_refs": []},
        }
        for name, args in calls.items():
            _first(engine.handle_tool_call(name, args), ONLY_WORDS)
        with monkeypatch.context() as patch:
            patch.setattr(evidence_pack, "RESPONSE_CHAR_CAP", 10)
            _first(engine.handle_tool_call("lcm_evidence_pack", calls["lcm_evidence_pack"]), ONLY_WORDS)

        def search(cap=None):
            started = _start(engine)
            if cap is not None:
                monkeypatch.setattr(tools, "_LCM_RETRIEVE_RESPONSE_CHAR_CAP", cap)
            return engine.handle_tool_call("lcm_retrieve", {
                "action": "search", "retrieval_id": started["retrieval_id"], "missing_slot": "visits",
                "tool": "lcm_recall", "tool_args": {"query": "visited"},
            })

        payload = _first(search(), ONLY_WORDS)
        assert "made no exact-evidence progress" in payload["termination_reason"]
        assert "response cap" in _first(search(cap=10), ONLY_WORDS)["error"]
        answers[0] = cut.replace("incomplete", "other")
        for name, args in calls.items():
            assert "incomplete" not in json.loads(engine.handle_tool_call(name, args))
    finally:
        engine.shutdown()


def test_descriptions_hold_for_the_reader_too():
    # The reader puts its own keys first, so no answer there "starts with" the key.
    for schema in (schemas.LCM_GREP, schemas.LCM_RECALL, schemas.LCM_RECENT):
        assert "If the answer has `incomplete`" in schema["description"]
        assert "starts with `incomplete`" not in schema["description"]


def complete_answers(engine, recent_engine, monkeypatch):
    """Answers whose searches all finish, on fixed clocks and made-up rows."""
    monkeypatch.setattr(tools.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(vector_store, "_monotonic", lambda: 100.0)
    monkeypatch.setattr(tools.time, "time", lambda: 1700000000.0)
    monkeypatch.setattr(tools, "resolve_provider", lambda _config: MockProvider())
    ids = [engine._store.append(session, {"role": "user", "content": f"{QUERY} plan {session}"})
           for session in ("session-cur", "session-b", "session-c")]
    node = _add_summary(engine, f"{QUERY} summary", session_id="session-cur", created_at=1.0, source_ids=ids[:1])
    _seed_summary_vectors(engine, [(node, (1.0, 0.0))])
    _seed_chunk_vectors(engine, [(store_id, 0, 0, 16, (1.0, 0.0)) for store_id in ids])

    def recall(**args):
        return tools.lcm_recall({"query": QUERY, **args}, engine=engine)

    answers = {
        "recall": recall(), "recall_no_hit": recall(time_from=1800000000),
        "recall_summaries": recall(include="summaries"), "recall_verbatim": recall(include="verbatim"),
        "recall_answer_ready": recall(detail="answer_ready"), "recall_other_sessions": recall(exclude_current_session=True),
    }
    engine._config.recall_delivery_unit = "session"
    answers["recall_session"] = recall()
    engine._config.recall_delivery_unit = "hits"
    for mode in ("full_text", "semantic", "hybrid"):
        answers[f"grep_{mode}"] = tools.lcm_grep({"query": QUERY, "mode": mode}, engine=engine)
    engine._config.embeddings_enabled = False
    answers["recall_words_only"] = recall()
    answers["recall_summaries_words_only"] = recall(include="summaries")
    answers["grep_semantic_off"] = tools.lcm_grep({"query": QUERY, "mode": "semantic"}, engine=engine)
    _leaf(recent_engine, DAY, "newest day")
    _raw(recent_engine, DAY - recent.timedelta(days=1), "uncovered message")
    answers["recent"] = _read(recent_engine, "3d")[0]
    answers["recent_legacy"] = _read(recent_engine, "today")[0]
    return answers


def test_complete_answers_are_unchanged(recall_engine, reader, monkeypatch):  # noqa: F811
    recorded = json.loads(RECORDED.read_text(encoding="utf-8"))
    monkeypatch.setattr(recall_session.tokens, "_get_encoder", lambda: None)
    answers = complete_answers(recall_engine, reader[0], monkeypatch)
    assert answers.keys() == recorded.keys()
    for name, raw in answers.items():
        assert raw == recorded[name], name
