"""While the local message index is being built, lcm_recall uses the vectors that exist together with the word search."""

import json
import sqlite3
import time
from types import SimpleNamespace

import pytest

from hermes_lcm import command, embedding_maintenance as maintenance, embedding_provider as providers, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.retrieval_core import indexed_sentence, keep_word_hits, words_then_meaning

QUESTION = "At how many degrees does the kiln fire?"
SAME_MEANING = "The pottery oven runs at 1240."  # shares no word with the question; the model below puts it close
FILLING = "chunk semantic index catching up"


@pytest.fixture
def engine(tmp_path, monkeypatch):
    class Model:
        """Close to the question: whatever speaks of the oven or of the kiln."""

        def __init__(self, **_kwargs):
            pass

        def query_embed(self, texts):
            return [[1.0, 0.0] for _ in texts]

        def embed(self, texts):
            return [[1.0, 0.0] if "pottery" in text else [0.95, 0.31] if "clay" in text else [0.9, 0.43] if "kiln" in text else [0.0, 1.0] for text in texts]

    def probe(_config):
        return {"provider": "fastembed", "model": "fixture", "available": True, "detail": "offline fixture"}

    monkeypatch.setattr(providers, "_load_fastembed", lambda: Model)
    monkeypatch.setattr(providers, "_FASTEMBED_MODELS", {})
    monkeypatch.setattr(providers, "probe_provider_availability", probe)
    monkeypatch.setattr(tools, "probe_provider_availability", probe)
    monkeypatch.setattr(tools, "default_semantic_cpu_limited", lambda _config: False)
    monkeypatch.setattr(LCMEngine, "_schedule_embedding_maintenance", lambda _self: None)  # only index() makes passes here
    config = LCMConfig(database_path=str(tmp_path / "lcm.db"), embeddings_enabled=True, embedding_provider="fastembed",
                       embedding_model="fixture", temporal_rollups_enabled=False)
    made = LCMEngine(config=config, hermes_home=str(tmp_path / "home"))
    maintenance.note_local_model_present(config)
    yield made
    made.shutdown()


def say(engine, session, *texts, role="user", age_days=0):
    ids = engine._store.append_batch(session, [{"role": role, "content": text} for text in texts])
    engine._store.connection.executemany(
        "UPDATE messages SET timestamp = ? WHERE store_id = ?", [(time.time() - age_days * 86400, i) for i in ids])
    engine._store.connection.commit()
    return ids


def index(engine, limit=None):
    """Passes as the background makes them: all, or the summaries and one piece of the messages.

    A piece counts as finished once the next pass has proven that it has no gap; that pass takes one more message.
    """
    if limit is None:
        for _ in range(60):
            if maintenance.run_incremental_embedding_pass(engine._store.db_path, engine._config) == (
                    "summaries=complete:0 chunks=complete:0"):
                return
        raise AssertionError("the index was not finished")
    if command._chunk_current_profile(command._embedding_read_connection(engine._store.db_path)) is None:
        assert not isinstance(command._embedding_register_profiles(
            engine._config, engine._store.db_path, allow_download=False), str)
    run = dict(apply=True, retry_uncertain=False)
    summaries = command._embedding_backfill_summary_run(engine._config, engine._store.db_path, limit=100, **run)
    for size in (limit, 1):
        chunks = command._chunk_backfill_run(engine._config, engine._store.db_path, limit=size, policy="", incremental=True, **run)
        assert summaries["error"] is None and chunks["error"] is None and chunks["remaining"], (summaries, chunks)


def record(engine, **changes):
    with sqlite3.connect(engine._store.db_path) as conn:
        key, value = conn.execute("SELECT key, value FROM metadata WHERE key LIKE 'embedding_catchup:chunk:%'").fetchone()
        value = {**json.loads(value), **changes}
        value = {name: item for name, item in value.items() if item is not ...}
        conn.execute("UPDATE metadata SET value = ? WHERE key = ?", (json.dumps(value), key))
    return value


def ask(engine, question=QUESTION, messages=None, **args):
    kwargs = {} if messages is None else {"messages": messages}
    result = json.loads(engine.handle_tool_call("lcm_recall", {"query": question, **args}, **kwargs))
    assert "error" not in result and not result.get("timeout"), result
    return result


def shown(result):
    return [hit.get("store_id") for hit in result["hits"]]


def history(engine, count=300, session="older"):
    """An old part without a word of the question."""
    return say(engine, session, *(f"remark {number} about the garden" for number in range(count)), age_days=200)


def test_the_second_question_of_a_new_chat_is_searched_by_meaning_too(engine):
    """The rows of the first question still wait for the index; they switched the search by meaning off for every chat."""
    [fact] = say(engine, "older", SAME_MEANING, age_days=30)
    history(engine, 179)
    index(engine)
    engine.on_session_start("new", conversation_id="new", context_length=200_000)
    say(engine, "new", "Good morning, which colour did we pick?")
    assert fact in shown(ask(engine))
    say(engine, "new", "Let me look.", "Green, for the hallway.", role="assistant")
    record(engine, remaining=True)
    say(engine, "new", QUESTION)

    second = ask(engine)

    assert fact in shown(second) and "chunk" in second["provenance"]["arms_run"]
    assert "indexed" not in second and second["degraded_reason"] == FILLING


def test_the_first_vectors_answer_and_the_answer_says_how_far_they_reach(engine):
    history(engine)
    [fact] = say(engine, "recent", SAME_MEANING, age_days=1)
    say(engine, "recent", *(f"note {number} about the shop" for number in range(9)), age_days=1)
    index(engine, limit=20)

    raw = engine.handle_tool_call("lcm_recall", {"query": QUESTION})
    result = json.loads(raw)

    assert fact in shown(result)
    assert raw.startswith('{"indexed": "search by meaning covers 20 of 310 messages so far"')
    assert result["degraded"] is True and result["degraded_reason"] == FILLING
    assert "chunk" in result["provenance"]["arms_run"]


def words_only(engine, **args):
    """The page the word search alone gives: without its receipt the index is not used."""
    with sqlite3.connect(engine._store.db_path) as conn:
        key, value = conn.execute("SELECT key, value FROM metadata WHERE key LIKE 'embedding_catchup:chunk:%'").fetchone()
        conn.execute("DELETE FROM metadata WHERE key = ?", (key,))
    result = ask(engine, **args)
    assert result["provenance"]["arms_run"] == ["fts"] and "receipt missing" in result["degraded_reason"]
    with sqlite3.connect(engine._store.db_path) as conn:
        conn.execute("INSERT INTO metadata (key, value) VALUES (?, ?)", (key, value))
    return shown(result)


@pytest.mark.parametrize("limit, by_words", [(3, 3), (8, 6), (10, 8), (25, 19)])
def test_the_page_of_the_word_search_stands_and_its_last_quarter_goes_by_meaning(engine, limit, by_words):
    say(engine, "older", *(f"The kiln had to fire at {number} degrees." for number in range(1200, 1206)), age_days=200)
    history(engine)
    say(engine, "recent", *(f"The kiln did fire, day {number}." for number in range(20)), age_days=1)
    meant = say(engine, "recent", *(f"{SAME_MEANING} Day {number}." for number in range(5)), age_days=1)
    index(engine, limit=25)
    before = words_only(engine, limit=limit)
    assert len(before) == limit and not set(before) & set(meant)

    result = ask(engine, limit=limit)

    assert result["indexed"] == indexed_sentence(25, 331)
    page = shown(result)
    assert page[:by_words] == before[:by_words] and len(page) == limit
    assert set(page[by_words:by_words + len(meant)]) <= set(meant)


@pytest.mark.parametrize("missing", [1, 200])
def test_a_few_new_messages_of_another_chat_change_at_most_a_quarter_of_the_page(engine, missing):
    history(engine, 200)
    say(engine, "older", *(f"The kiln had to fire at {number} degrees." for number in range(1200, 1206)), age_days=200)
    [fact] = say(engine, "older", SAME_MEANING, age_days=1)
    say(engine, "recent", *(f"The kiln did fire, day {number}." for number in range(5)), age_days=1)
    index(engine)
    complete = ask(engine)
    assert fact in shown(complete) and "indexed" not in complete
    say(engine, "other", *(f"kiln remark {number}" for number in range(missing)))
    record(engine, remaining=True)

    behind = ask(engine)

    assert "indexed" not in behind  # a few messages nearly always wait in a running chat
    assert behind["degraded_reason"] == FILLING
    late = set(shown(behind)) - set(shown(complete))
    assert len(late) == min(missing, 2)
    assert [i for i in shown(behind) if i not in late] == [i for i in shown(complete) if i in shown(behind)]


def test_what_another_chat_said_a_moment_ago_stays_on_the_page(engine):
    """Only the word search can find it yet, and more than a page of older messages is found by both searches."""
    history(engine, 40)
    say(engine, "older", *(f"The kiln did fire, day {number}." for number in range(30)), age_days=100)
    index(engine)
    [first, second, third] = say(engine, "other", *(f"The kiln does fire at {number} degrees now." for number in (1240, 1250, 1260)))
    record(engine, remaining=True)
    before = [i for i in words_only(engine) if i in (first, second, third)]
    page = shown(ask(engine))
    assert len(before) == 3 and len(page) == 8 and [i for i in page if i in before] == sorted(before[:2], key=page.index)


def best_word_hit_low_on_the_page(engine, near, others=1):
    """An old message with the most words of the question and no vector close to it stands behind ``near`` other hits."""
    [best] = say(engine, "older", "At how many degrees, how many degrees, does it fire?", age_days=100)
    say(engine, "older", *(f"{SAME_MEANING} Day {number}." for number in range(others)), age_days=1)
    say(engine, "older", *(f"The kiln did fire, day {number}." for number in range(near - others)), age_days=1)
    index(engine)
    return best


@pytest.mark.parametrize("session", ["other", "now"])
def test_a_waiting_message_does_not_take_the_place_of_the_best_word_hit(engine, session):
    engine.on_session_start("now", conversation_id="now", context_length=200_000)
    best = best_word_hit_low_on_the_page(engine, 7)
    assert shown(ask(engine))[7] == best
    [waiting] = say(engine, session, "The kiln is cold.")
    say(engine, "third", "Nothing about it.")  # rows of the running turn alone would not count as missing
    record(engine, remaining=True)
    assert {best, waiting} <= set(words_only(engine))
    page = shown(ask(engine))
    assert len(page) == 8 and {best, waiting} <= set(page)


@pytest.mark.parametrize("near", [5, 12, 20])
def test_the_best_word_hit_is_on_a_page_of_any_size(engine, near):
    engine.on_session_start("now", conversation_id="now", context_length=200_000)
    history(engine, 40)  # more indexed than missing
    best = best_word_hit_low_on_the_page(engine, near)
    for session in ("other", "now"):
        say(engine, session, *(f"The kiln is cold, {number}." for number in range(12)))
    record(engine, remaining=True)
    assert [limit for limit in range(4, 26) if best not in shown(ask(engine, limit=limit))] == []


def test_from_201_missing_messages_on_the_word_page_stands(engine):
    history(engine, 200)
    say(engine, "recent", *(f"The kiln did fire, day {number}." for number in range(20)), age_days=1)
    say(engine, "recent", *(f"{SAME_MEANING} Day {number}." for number in range(20)), age_days=1)
    index(engine)
    new = say(engine, "other", *(f"kiln remark {number}" for number in range(200)))
    record(engine, remaining=True)
    usual = shown(ask(engine))
    new += say(engine, "other", "kiln remark 200")
    before = words_only(engine)
    result = ask(engine)
    assert shown(result)[:6] == before[:6] != usual[:6]
    assert result["indexed"] == indexed_sentence(240, 441)


@pytest.mark.parametrize("indexed", [20, 60])
def test_a_small_store_that_is_mostly_missing_keeps_the_word_page(engine, indexed):
    say(engine, "older", *(f"The kiln had to fire at {number} degrees." for number in range(1200, 1206)), age_days=1)
    history(engine, 150)
    say(engine, "recent", *(f"The kiln did fire, day {number}." for number in range(20)), age_days=1)
    index(engine, limit=indexed)
    assert shown(ask(engine))[:6] == words_only(engine)[:6]


def test_a_gap_inside_the_index_does_not_count_as_indexed(engine):
    """A manual backfill takes the newest messages first and stops at its limit, here in the middle of an import."""
    say(engine, "recent", *(f"The kiln did fire, day {number}." for number in range(20)), age_days=1)
    index(engine)
    say(engine, "import", *(f"The kiln had to fire at {number} degrees." for number in range(1200, 1206)), age_days=1)
    history(engine, 800, "import")
    run = command._chunk_backfill_run(
        engine._config, engine._store.db_path, apply=True, limit=200, retry_uncertain=False, policy="")
    assert run["error"] is None and run["remaining"]
    for _ in range(2):
        result = ask(engine)
        assert shown(result)[:6] == words_only(engine)[:6]
        assert result["indexed"] == indexed_sentence(20, 826)
        index(engine, limit=20)
    index(engine)
    assert "indexed" not in ask(engine)


def test_the_full_policy_proves_no_range_and_keeps_to_words(engine):
    """Two manual backfills with a limit leave a gap that only this policy cannot see."""
    engine._config.embedding_content_policy = "full"
    history(engine, 200)
    run = dict(apply=True, retry_uncertain=False, policy="full")
    assert not isinstance(command._embedding_register_profiles(
        engine._config, engine._store.db_path, allow_download=False), str)
    command._embedding_backfill_summary_run(engine._config, engine._store.db_path, limit=1, apply=True, retry_uncertain=False)
    command._chunk_backfill_run(engine._config, engine._store.db_path, limit=30, **run)
    history(engine, 100, "import")
    left = command._chunk_backfill_run(engine._config, engine._store.db_path, limit=20, **run)
    assert left["error"] is None and left["remaining"]
    say(engine, "recent", "The kiln is hot.")
    result = ask(engine)
    assert "indexed" not in result and FILLING in result["degraded_reason"]
    assert result["provenance"]["arms_run"] == ["fts"]


def test_a_count_that_does_not_end_leaves_the_words_their_time(engine, monkeypatch):
    history(engine)
    say(engine, "recent", "The kiln is hot.", age_days=1)
    index(engine, limit=20)
    before, limits, real = words_only(engine), [], tools._lcm_recall_fts_arm

    def endless(conn, *_args, **_kwargs):
        conn.execute("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n").fetchone()

    def timed(*args, **kwargs):
        limits.append(kwargs["deadline"] - time.monotonic())
        return real(*args, **kwargs)

    monkeypatch.setattr(command, "_chunk_current_profile", endless)
    monkeypatch.setattr(tools, "_lcm_recall_fts_arm", timed)
    result = ask(engine)
    assert limits[0] > 5.5
    assert shown(result) == before and result["provenance"]["arms_run"] == ["fts"]
    assert "indexed" not in result and result["degraded_reason"] == FILLING


def test_this_chat_keeps_at_most_half_of_the_page(engine):
    engine.on_session_start("now", conversation_id="now", context_length=200_000)
    meant = say(engine, "older", *(f"{SAME_MEANING} Day {number}." for number in range(20)), age_days=1)
    index(engine)
    said = say(engine, "now", *(f"The kiln did fire, try {number}." for number in range(8)))
    record(engine, remaining=True)
    page = shown(ask(engine))
    assert len(set(page) & set(said)) == 4 and len(set(page) & set(meant)) == 4


def test_what_this_chat_said_two_turns_ago_stays_on_the_page(engine, monkeypatch):
    engine.on_session_start("now", conversation_id="now", context_length=200_000)
    say(engine, "older", *(f"The kiln did fire at {number} degrees." for number in range(1100, 1106)), age_days=1)
    say(engine, "older", *(f"{SAME_MEANING} Day {number}." for number in range(20)), age_days=1)
    say(engine, "now", "A kiln for sale?")
    index(engine)
    [fact, *_rest] = say(engine, "now", "We sold the kiln to Ada.", "Good.", "And the shed?", "Later.")
    say(engine, "other", "one row of another chat")
    record(engine, remaining=True)
    assert fact in words_only(engine)
    result = ask(engine)
    assert result["degraded_reason"] == FILLING
    assert fact in shown(result)
    seen = []
    monkeypatch.setattr(tools, "keep_word_hits", lambda ordered, words, *_a, **_k: seen.append(ids(words)) or ordered)
    assert fact not in shown(ask(engine))  # the usual order alone loses it
    assert seen == [[fact]]  # and what the index has reached needs no such place


def test_messages_the_agent_still_sees_get_no_place_of_their_own(engine):
    """Right after a question its own rows are the newest ones without a vector, and they repeat its words."""
    engine.on_session_start("now", conversation_id="now", context_length=200_000)
    meant = say(engine, "older", *(f"{SAME_MEANING} Day {number}." for number in range(20)), age_days=1)
    index(engine)
    live = [{"role": "user", "content": "What was that about the kiln?"}, {"role": "assistant", "content": "Your kiln, in the shed."},
            {"role": "user", "content": QUESTION}]
    engine.handle_tool_call("lcm_status", {}, messages=live)
    record(engine, remaining=True)
    result = ask(engine, messages=live)
    assert result["degraded_reason"] == FILLING
    assert len(result["hits"]) == 8 and set(shown(result)) <= set(meant)


@pytest.mark.parametrize("case, reason", [
    ("no receipt", "catch-up receipt missing"),
    ("no receipt for the summaries", "summary semantic index catching up (coverage not certified"),
    ("receipt of an older version", FILLING),
    ("another model", "belongs to the model"),
    ("another provider", "store's profile belongs to voyage"),
    ("stale prefix", "prefix settings changed"),
    ("model not ready", "using full-text recall"),
    ("package missing", "local semantic recall unavailable"),
])
def test_every_other_reason_still_leaves_the_answer_to_the_words(engine, monkeypatch, case, reason):
    history(engine)
    say(engine, "recent", SAME_MEANING, "The kiln is hot.", age_days=1)
    index(engine, limit=20)
    with sqlite3.connect(engine._store.db_path) as conn:
        if case == "no receipt":
            conn.execute("DELETE FROM metadata WHERE key LIKE 'embedding_catchup:chunk:%'")
        elif case == "no receipt for the summaries":
            conn.execute("DELETE FROM metadata WHERE key LIKE 'embedding_catchup:summary:%'")
        elif case == "another model":
            conn.execute("UPDATE lcm_embedding_profile SET model_name = 'other'")
        elif case == "another provider":
            conn.execute("UPDATE lcm_embedding_profile SET provider = 'voyage'")
            engine._config.embeddings_enabled_explicit = False  # nobody asked for the local model
        elif case == "stale prefix":
            conn.execute("UPDATE lcm_embedding_profile SET revision = 'x+prefix:1'")
    if case == "receipt of an older version":
        record(engine, indexed_from=..., indexed_through=...)
    elif case == "model not ready":
        monkeypatch.setattr(maintenance, "local_model_state", lambda _config: ("preparing", ""))
    elif case == "package missing":
        monkeypatch.setattr(tools, "probe_provider_availability", lambda _config: {"available": False})
    monkeypatch.setattr(tools, "_lcm_grep_embed_query", lambda *_a, **_k: pytest.fail("no search by meaning here"))

    result = ask(engine)

    assert reason in result["degraded_reason"] and "indexed" not in result
    assert result["provenance"]["arms_run"] == ["fts"]
    assert result["provenance"]["coverage"] == {"fts": "ok", "summary": "none", "chunk": "none"}


def test_missing_summaries_alone_do_not_switch_the_messages_off(engine):
    [fact] = say(engine, "recent", SAME_MEANING, age_days=1)
    index(engine)
    for number in range(3):
        engine._dag.add_node(SummaryNode(session_id="recent", depth=0, summary=f"pottery {number}", created_at=1.0, latest_at=1.0))
    run = dict(apply=True, retry_uncertain=False)
    assert command._embedding_backfill_summary_run(engine._config, engine._store.db_path, limit=1, **run)["remaining"]
    result = ask(engine)
    assert fact in shown(result) and set(result["provenance"]["arms_run"]) >= {"summary", "chunk"}
    assert "indexed" not in result  # every message is covered
    assert result["degraded_reason"] == "summary semantic index catching up (2 rows not yet embedded)"
    # Summaries only: a part of them must not pass for all, so the words answer as before (#1956).
    only = ask(engine, include="summaries")
    assert "fts" in only["provenance"]["coverage"] and only["provenance"]["coverage"]["summary"] == "none"
    assert only["degraded_reason"] == result["degraded_reason"]


def test_an_open_row_with_every_message_covered_needs_no_sentence(engine):
    [fact] = say(engine, "recent", SAME_MEANING, age_days=1)
    say(engine, "recent", "The kiln is hot.", age_days=1)
    index(engine)
    record(engine, remaining=True)
    result = ask(engine)
    assert fact in shown(result) and "indexed" not in result and result["degraded_reason"] == FILLING


def test_a_complete_index_never_reaches_the_new_code(engine, monkeypatch):
    say(engine, "recent", SAME_MEANING, "The kiln is hot.", age_days=1)
    index(engine)
    for name in ("words_then_meaning", "keep_word_hits"):
        monkeypatch.setattr(tools, name, lambda *_a, **_k: pytest.fail("nothing is missing"))
    monkeypatch.setattr(tools, "_recall_index_reach", lambda *_a, **_k: pytest.fail("nothing is missing"))
    result = ask(engine)
    assert next(iter(result)) == "query" and result["degraded"] is False


def test_the_word_search_keeps_its_whole_time(engine, monkeypatch):
    """It carries most of the answer until the index is complete, so it is not cut to a quarter of the time."""
    history(engine)
    say(engine, "recent", "The kiln is hot.", age_days=1)
    index(engine, limit=20)
    limits, real = [], tools._lcm_recall_fts_arm

    def timed(*args, **kwargs):
        limits.append(kwargs["deadline"] - time.monotonic())
        return real(*args, **kwargs)

    monkeypatch.setattr(tools, "_lcm_recall_fts_arm", timed)
    ask(engine)
    index(engine)
    ask(engine)
    assert limits[0] > 7 and limits[1] < 2.5


def test_the_receipt_names_the_messages_the_index_has_reached(engine):
    ids = history(engine, 50)
    index(engine, limit=20)
    reached = record(engine)
    assert (reached["indexed_from"], reached["indexed_through"]) == (ids[-20], ids[-1])
    later = say(engine, "import", *(f"imported {number}" for number in range(40)))
    while (reached := record(engine))["indexed_through"] != later[-1]:  # new rows and old ones are proven in turn
        low, high, count, total = tools._recall_index_reach(engine, time.monotonic() + 5)
        with sqlite3.connect(engine._store.db_path) as conn:
            done = {row[0] for row in conn.execute("SELECT store_id FROM lcm_chunk_meta")}
        assert set(range(low, high + 1)) <= done and count == high + 1 - low and total == 90
        index(engine, limit=10)
    assert reached["indexed_from"] < ids[-20]


def test_counting_reads_no_message_text(engine, monkeypatch):
    history(engine, 1000)
    index(engine, limit=20)
    seen, connect = [], sqlite3.connect

    def traced(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(seen.append)
        return conn

    monkeypatch.setattr(sqlite3, "connect", traced)
    assert tools._recall_index_reach(engine, time.monotonic() + 5)[2:] == (20, 1000)
    [count] = [sql for sql in seen if "COUNT(CASE" in sql]
    [plan] = connect(engine._store.db_path).execute("EXPLAIN QUERY PLAN " + count).fetchall()
    assert "COVERING INDEX" in plan[3]
    assert tools._recall_index_reach(engine, time.monotonic() - 1) is None  # no time left: words only


def test_hits_by_meaning_that_the_agent_still_sees_come_last(engine):
    engine.on_session_start("now", conversation_id="now", context_length=200_000)
    history(engine)
    [fact] = say(engine, "older", "The clay stove runs at 1240.", age_days=1)
    live = [{"role": "user", "content": f"{SAME_MEANING} Seen {number}."} for number in range(4)]
    engine.handle_tool_call("lcm_status", {}, messages=live)
    say(engine, "older", *(f"The kiln did fire, day {number}." for number in range(9)), age_days=1)
    index(engine, limit=20)
    result = ask(engine, messages=live)
    assert "indexed" in result and shown(result)[6] == fact


def six_hits_that_go_last(engine, kind):
    """The best word hits of all: messages the agent still sees, or earlier answers of this tool."""
    if kind == "seen":
        live = [{"role": "user", "content": f"At how many degrees does the kiln fire? Seen {number}."} for number in range(6)]
        engine.handle_tool_call("lcm_status", {}, messages=live)
        return [row["store_id"] for row in engine._store.get_session_messages("now")], live
    rows = [{"role": "tool", "tool_name": "lcm_recall", "content": f"At how many degrees does the kiln fire? Copy {number}."}
            for number in range(6)]
    return engine._store.append_batch("other", rows), None


@pytest.mark.parametrize("limit", [4, 8])
@pytest.mark.parametrize("kind", ["seen", "own answers"])
def test_with_the_history_missing_what_the_agent_sees_stands_behind_the_rest(engine, kind, limit):
    engine.on_session_start("now", conversation_id="now", context_length=200_000)
    history(engine)
    meant = say(engine, "older", *(f"{SAME_MEANING} Day {number}." for number in range(8)), age_days=1)
    index(engine, limit=7)
    last, live = six_hits_that_go_last(engine, kind)
    assert len(last) == 6 and set(words_only(engine)) <= set(last)

    result = ask(engine, messages=live, limit=limit)

    assert "indexed" in result and len(result["hits"]) == limit
    assert set(shown(result)) <= set(meant)
    longer = shown(ask(engine, messages=live, limit=12))
    assert set(longer[:8]) == set(meant) and set(longer[8:]) <= set(last)


def test_with_the_history_missing_what_the_agent_sees_is_shown_when_nothing_else_is_found(engine):
    engine.on_session_start("now", conversation_id="now", context_length=200_000)
    history(engine)
    last, live = six_hits_that_go_last(engine, "seen")
    index(engine, limit=5)
    result = ask(engine, messages=live)
    assert "indexed" in result and sorted(shown(result)) == last


def test_a_word_search_without_weight_gets_no_page(engine):
    engine._config.recall_arm_weights = {"fts": 0.0, "summary": 1.0, "chunk": 1.0}
    history(engine)
    meant = say(engine, "recent", *(f"{SAME_MEANING} Day {number}." for number in range(9)), age_days=1)
    say(engine, "recent", *(f"The kiln did fire, day {number}." for number in range(9)), age_days=1)
    index(engine, limit=20)
    assert set(shown(ask(engine))) <= set(meant)


def test_a_search_by_meaning_without_weight_gets_no_places(engine):
    history(engine)
    say(engine, "recent", *(f"The kiln did fire, day {number}." for number in range(9)), age_days=1)
    say(engine, "recent", *(f"{SAME_MEANING} Day {number}." for number in range(9)), age_days=1)
    index(engine, limit=20)
    engine._config.recall_arm_weights = {"fts": 1.0, "summary": 1.0, "chunk": 0.0}
    words = words_only(engine)
    result = ask(engine)
    assert "indexed" in result and len(words) == 8 and shown(result) == words


def test_a_locked_database_holds_the_count_up_no_longer_than_its_time(engine, tmp_path):
    history(engine)
    index(engine, limit=20)
    copy = tmp_path / "copy.db"
    with sqlite3.connect(copy) as target:
        engine._store.connection.backup(target)
    target.execute("PRAGMA journal_mode = DELETE")
    there = SimpleNamespace(_store=SimpleNamespace(db_path=copy))
    assert tools._recall_index_reach(there, time.monotonic() + 5)[2:] == (20, 300)
    target.execute("BEGIN EXCLUSIVE")
    started = time.monotonic()
    assert tools._recall_index_reach(there, started + 0.3) is None
    assert time.monotonic() - started < 1.5
    target.close()


def test_a_deleted_vector_takes_the_range_with_it_until_the_next_pass(engine):
    history(engine)
    [fact] = say(engine, "recent", SAME_MEANING, age_days=1)
    say(engine, "recent", *(f"The kiln did fire, day {number}." for number in range(9)), age_days=1)
    index(engine, limit=20)
    assert fact in shown(ask(engine))
    with sqlite3.connect(engine._store.db_path) as conn:
        assert conn.execute("DELETE FROM lcm_chunk_meta WHERE store_id = ?", (fact,)).rowcount == 1

    result = ask(engine)

    assert "indexed" not in result and result["provenance"]["arms_run"] == ["fts"]
    assert result["degraded_reason"] == FILLING
    for _ in range(3):
        command._chunk_backfill_run(engine._config, engine._store.db_path, limit=20, policy="", incremental=True, apply=True, retry_uncertain=False)
    assert "indexed" in ask(engine) and fact in shown(ask(engine))


def test_a_cut_search_still_comes_first(engine, monkeypatch):
    history(engine)
    say(engine, "recent", "The kiln is hot.", age_days=1)
    index(engine, limit=20)

    def slow(*_args, **_kwargs):
        raise TimeoutError

    monkeypatch.setattr(tools, "_lcm_recall_chunk_arm", slow)
    result = json.loads(engine.handle_tool_call("lcm_recall", {"query": QUESTION}))
    assert list(result)[:3] == ["incomplete", "indexed", "query"]
    assert [hit["session_id"] for hit in result["hits"]] == ["recent"]


def test_unasked_memory_keeps_its_word_hits_too(engine):
    old = say(engine, "older", "The kiln had to fire at 1240 degrees.", age_days=200)
    history(engine)
    say(engine, "recent", *(f"{SAME_MEANING} Day {number}." for number in range(9)), age_days=1)
    index(engine, limit=20)
    result = json.loads(tools.lcm_recall({"query": QUESTION, "limit": 4}, engine=engine, fts_anchor=False))
    assert shown(result)[0] == old[0] and len(result["hits"]) == 4


def test_unasked_memory_gets_the_score_of_both_searches(engine):
    """Proactive recall drops hits by their score; that of the words alone lies under its floor."""
    engine._config.proactive_recall_enabled = True
    history(engine)
    say(engine, "recent", "The pottery kiln did fire at 1240 degrees.", age_days=1)
    index(engine, limit=8)
    note = engine._build_proactive_recall_message([{"role": "user", "content": QUESTION}], "assistant", set())
    assert note and "The pottery kiln did fire at 1240 degrees." in note["content"]


def test_unasked_memory_gives_this_chat_no_places(engine, monkeypatch):
    say(engine, "older", *(f"The kiln did fire at {number} degrees." for number in range(1100, 1106)), age_days=1)
    index(engine)
    say(engine, engine.current_session_id or "now", "We sold the kiln to Ada.")
    record(engine, remaining=True)
    monkeypatch.setattr(tools, "keep_word_hits", lambda *_a, **_k: pytest.fail("it drops hits by their own score"))
    assert json.loads(tools.lcm_recall({"query": QUESTION}, engine=engine, fts_anchor=False))["hits"]


def entries(*ids):
    return [{"hit": {"store_id": i}} for i in ids]


def ids(ordered):
    return [entry["hit"]["store_id"] for entry in ordered]


@pytest.mark.parametrize("limit, page", [
    (8, [1, 2, 3, 4, 5, 6, 20, 21]),  # 2 is on the page already and uses no place
    (4, [1, 2, 3, 20]),
    (3, [1, 2, 3]),
])
def test_the_last_quarter_goes_to_what_the_words_did_not_find(limit, page):
    after = words_then_meaning(entries(1, 2, 3, 4, 5, 6, 7, 8, 9), entries(2, 20, 21, 7, 22), entries(30, 1, 20), limit)
    assert ids(after)[:limit] == page
    assert sorted(ids(after)) == [1, 2, 3, 4, 5, 6, 7, 8, 9, 20, 21, 22, 30]


def test_a_short_word_page_is_filled_by_meaning():
    assert ids(words_then_meaning(entries(1), entries(20, 1, 21), entries(30, 20, 31), 4)) == [1, 20, 21, 30, 31]


def test_kept_messages_take_the_lowest_other_places():
    ordered = entries(1, 2, 3, 4, 11, 12, 13)
    assert ids(keep_word_hits(ordered, entries(11), 4)) == [1, 2, 3, 11, 4, 12, 13]
    assert ids(keep_word_hits(ordered, entries(3, 11, 12), 4)) == [1, 3, 11, 12, 2, 4, 13]
    assert ids(keep_word_hits(ordered, entries(11), 4, anchor=ordered[3]))[:4] == [1, 2, 4, 11]
    assert keep_word_hits(ordered, entries(2), 4) is ordered
