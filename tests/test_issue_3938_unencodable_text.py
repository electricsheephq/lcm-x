"""#3938: a text the local model cannot encode stays out of the index alone, not with its whole batch."""

import json
import sqlite3

import pytest

from hermes_lcm import command, embedding_maintenance as maintenance, embedding_provider as providers, tools
from hermes_lcm.command import handle_lcm_command
from hermes_lcm.dag import SummaryNode
from tests.test_recall_partial_index import FILLING, ask, engine as engine, index, say

BAD = "cursed"


@pytest.fixture
def model(engine, monkeypatch):
    """The local model of the engine; `fails` decides which call raises."""

    class Model:
        fails = staticmethod(lambda texts: any(BAD in text for text in texts))
        error = RuntimeError("cannot encode this text")
        works = True

        def __init__(self, **_kwargs):
            pass

        def query_embed(self, texts):
            if not Model.works:
                raise Model.error
            return [[1.0, 0.0] for _ in texts]

        def embed(self, texts):
            if not Model.works or Model.fails(texts):
                raise Model.error
            return [[0.0, 1.0] for _ in texts]

    monkeypatch.setattr(providers, "_load_fastembed", lambda: Model)
    return Model


def rows(engine, sql, *args):
    with sqlite3.connect(engine._store.db_path) as conn:
        return conn.execute(sql, args).fetchall()


def indexed(engine):
    return {row[0] for row in rows(engine, "SELECT store_id FROM lcm_chunk_meta")}


def kept_back(engine):
    return rows(engine, "SELECT embedded_id, state, last_error FROM lcm_embedding_backfill_inflight")


def proven_range(engine):
    with sqlite3.connect(engine._store.db_path) as conn:
        [(identity,)] = conn.execute("SELECT identity_hash FROM lcm_embedding_profile WHERE active = 1 AND task = 'chunk'")
        return command._proven_chunk_range(conn, identity)


def sliced_passes(engine, count):
    """Background passes as they run for the local model, each uncertain row moved past its ten minutes."""
    state = {}
    for _ in range(count):
        outcome = maintenance.run_incremental_embedding_pass(engine._store.db_path, engine._config, slice_state=state)["outcome"]
        with sqlite3.connect(engine._store.db_path) as conn:
            conn.execute("UPDATE lcm_embedding_backfill_inflight SET claimed_at = claimed_at - 700, updated_at = updated_at - 700")
    return outcome


@pytest.mark.parametrize("passes", ["whole", "sliced"])
def test_only_the_bad_message_stays_out_and_the_catch_up_ends(engine, model, passes):
    ids = say(engine, "chat", *(f"{BAD if n == 50 else 'plain'} remark {n}" for n in range(100)))
    if passes == "whole":
        index(engine)
    else:
        assert sliced_passes(engine, 40).endswith("complete")

    assert indexed(engine) == set(ids) - {ids[50]}
    [(chunk, state, error)] = kept_back(engine)
    assert (chunk, state) == (f"{ids[50]}:0", "uncertain")
    assert error == "not_indexable: provider_error:cannot encode this text"
    assert FILLING not in json.dumps(ask(engine, "plain remark 7"))
    assert "embedding_backlog_chunks: 0 (not indexable 1)" in handle_lcm_command("status", engine).splitlines()

    # Later messages are indexed as usual and the bad one is not sent again.
    model.fails = staticmethod(lambda texts: pytest.fail("sent again") if any(BAD in text for text in texts) else False)
    [later] = say(engine, "chat", "one more plain remark")
    index(engine)
    assert later in indexed(engine) and len(kept_back(engine)) == 1


@pytest.mark.parametrize("bad", [None, 0, 5, 39])
def test_messages_older_than_the_bad_one_count_as_indexed(engine, model, bad):
    """While newer messages wait, recall searches the proven range by meaning; the bad message must not cut it short."""
    ids = say(engine, "chat", *(f"{BAD if n == bad else 'plain'} remark {n}" for n in range(40)))
    index(engine)
    index(engine)  # one more pass proves the older end of the range

    assert proven_range(engine) == (ids[0], ids[-1])

    [later] = say(engine, "chat", "one more plain remark")
    index(engine)
    assert proven_range(engine) == (ids[0], later)
    [last] = say(engine, "chat", "and another plain remark")
    assert "status: complete" in handle_lcm_command("embed backfill --corpus chunks --apply", engine)
    assert proven_range(engine) == (ids[0], last)


def test_the_other_chunks_of_a_message_are_not_lost_with_the_bad_one(engine, model):
    """The first chunk is marked before any other chunk of its message has a vector."""
    text = "\n\n".join(f"{BAD if n == 0 else 'plain'} sentence number {n} about the garden and the shed." for n in range(400))
    [older, long, newer] = say(engine, "chat", "older plain remark", text, "plain remark")
    chunks = {c.chunk_id for c in command.chunk_message(long, "user", text, policy="conversational")}
    assert not isinstance(command._embedding_register_profiles(engine._config, engine._store.db_path, allow_download=False), str)

    def one(retry):
        command._chunk_backfill_run(engine._config, engine._store.db_path, apply=True, limit=1,
                                    retry_uncertain=retry, policy="", incremental=True)

    for retry in (False, False, False, True):  # newest first: the three messages, then the first long chunk alone
        one(retry)
    with sqlite3.connect(engine._store.db_path) as conn:  # the others as a stop before their request leaves them
        conn.execute("DELETE FROM lcm_embedding_backfill_inflight WHERE embedded_id != ?", (f"{long}:0",))
    one(True)
    assert kept_back(engine)[0][2].startswith("not_indexable") and indexed(engine) == {older, newer}
    index(engine)
    assert {row[0] for row in rows(engine, "SELECT chunk_id FROM lcm_chunk_meta WHERE store_id = ?", long)} == chunks - {f"{long}:0"}


def test_an_operator_retry_still_sends_a_text_that_was_not_indexable(engine, model):
    ids = say(engine, "chat", f"{BAD} remark", "plain remark")
    index(engine)
    assert indexed(engine) == {ids[1]}

    model.fails = staticmethod(lambda texts: False)
    handle_lcm_command("embed backfill --corpus chunks --apply --retry-uncertain", engine)

    assert indexed(engine) == set(ids) and kept_back(engine) == []


def test_a_limited_operator_retry_leaves_the_other_texts_marked(engine, model):
    say(engine, "chat", f"{BAD} remark", f"{BAD} remark too", "plain remark")
    index(engine)
    marked = {row[0] for row in kept_back(engine) if row[2].startswith("not_indexable: ")}
    assert len(marked) == 2

    model.fails = staticmethod(lambda texts: False)
    handle_lcm_command("embed backfill --corpus chunks --apply --retry-uncertain --limit 1", engine)

    [(left, _state, error)] = kept_back(engine)
    assert left in marked and error.startswith("not_indexable: ")


def test_a_text_that_fails_once_alone_is_sent_again(engine, model):
    """A lack of memory can end one call while the model works for the next one."""
    ids = say(engine, "chat", f"{BAD} remark", "plain remark")
    model.error = MemoryError("temporary allocation failure")
    for _ in range(2):  # with its batch, then alone
        maintenance.run_incremental_embedding_pass(engine._store.db_path, engine._config)
    [(_chunk, state, error)] = kept_back(engine)
    assert state == "uncertain" and error.startswith("failed_alone: ")

    model.fails = staticmethod(lambda texts: False)
    index(engine)
    assert indexed(engine) == set(ids) and kept_back(engine) == []


def test_one_bad_chunk_of_a_long_message_does_not_keep_the_catch_up_open(engine, model):
    paragraphs = [f"{BAD if n == 200 else 'plain'} sentence number {n} about the garden and the shed." for n in range(400)]
    [long] = say(engine, "chat", "\n\n".join(paragraphs))
    chunks = {c.chunk_id for c in command.chunk_message(long, "user", engine._store.get(long)["content"], policy="conversational")}
    index(engine)

    [(bad, _state, _error)] = kept_back(engine)
    assert len(chunks) > 2
    assert {row[0] for row in rows(engine, "SELECT chunk_id FROM lcm_chunk_meta")} == chunks - {bad}
    assert FILLING not in json.dumps(ask(engine, "garden"))


def test_a_bad_summary_stays_out_alone(engine, model):
    nodes = [str(engine._dag.add_node(SummaryNode(
        session_id="chat", depth=0, summary=f"{BAD if n == 3 else 'plain'} summary {n}", created_at=1.0, latest_at=1.0,
    ))) for n in range(10)]
    say(engine, "chat", "plain remark")
    index(engine)

    assert {row[0] for row in rows(engine, "SELECT embedded_id FROM lcm_embedding_meta WHERE embedded_kind = 'summary'")} == (
        set(nodes) - {nodes[3]})
    assert [row[0] for row in kept_back(engine)] == [nodes[3]]


@pytest.mark.parametrize("failure", ["model", "timeout", "rate limit", "open circuit"])
def test_a_failure_that_may_pass_marks_nothing(engine, model, failure):
    ids = say(engine, "chat", *(f"{BAD if n == 2 else 'plain'} remark {n}" for n in range(5)))

    def index_once():
        maintenance.run_incremental_embedding_pass(engine._store.db_path, engine._config)

    if failure == "model":
        say(engine, "chat", "plain remark")
        index_once()  # registers the profiles while the model works
        with sqlite3.connect(engine._store.db_path) as conn:
            conn.execute("UPDATE lcm_embedding_backfill_inflight SET last_error = 'earlier failure'")
        model.works = False
    else:
        model.error = {
            "timeout": providers.LocalEmbeddingTimeout,
            "rate limit": providers.ProviderRateLimited,
            "open circuit": providers.ProviderCircuitOpen,
        }[failure]("FastEmbed did not encode it")
    for _ in range(3):
        index_once()
    assert kept_back(engine)
    assert not [row for row in kept_back(engine) if (row[2] or "").startswith("not_indexable")]

    # Once the cause is gone, the next passes finish the index.
    model.works, model.fails = True, staticmethod(lambda texts: False)
    index(engine)
    assert set(ids) <= indexed(engine) and kept_back(engine) == []


def test_a_long_text_is_not_set_aside_while_every_long_text_fails(engine, model):
    """A lack of memory can stop long texts only; the text at fault is the one that fails while others its length pass."""
    good = " ".join(f"sentence {n} about the garden" for n in range(40))
    ids = say(engine, "chat", good, f"{BAD} remark", "plain remark")
    model.error = MemoryError("temporary allocation failure")
    model.fails = staticmethod(lambda texts: any(BAD in text or len(text) > 500 for text in texts))
    for _ in range(6):  # with the batch, then each one alone
        maintenance.run_incremental_embedding_pass(engine._store.db_path, engine._config)
    marked = {row[0]: row[2].startswith("not_indexable: ") for row in kept_back(engine)}
    assert marked == {f"{ids[0]}:0": False, f"{ids[1]}:0": True}
    assert indexed(engine) == {ids[2]}  # the short ones are not kept back by it

    model.fails = staticmethod(lambda texts: any(BAD in text for text in texts))
    index(engine)
    assert indexed(engine) == {ids[0], ids[2]}
    assert [row[0] for row in kept_back(engine)] == [f"{ids[1]}:0"]


def test_new_messages_join_the_proven_range_in_one_pass_next_to_a_marked_one(engine, model):
    ids = say(engine, "chat", *(f"{BAD if n == 5 else 'plain'} remark {n}" for n in range(40)))
    index(engine)
    index(engine)
    [later] = say(engine, "chat", "one more plain remark")
    maintenance.run_incremental_embedding_pass(engine._store.db_path, engine._config)
    assert proven_range(engine) == (ids[0], later)


def test_doctor_lists_a_bad_summary(engine, model):
    nodes = [engine._dag.add_node(SummaryNode(
        session_id="chat", depth=0, summary=f"{BAD if n == 3 else 'plain'} summary {n}", created_at=1.0, latest_at=1.0,
    )) for n in range(10)]
    say(engine, "chat", "plain remark")
    index(engine)
    readiness = tools._embedding_readiness(engine, {"available": True, "provider": "fastembed"})
    assert f"coverage: {len(nodes) - 1}/{len(nodes)} summaries; not indexable 1;" in readiness
