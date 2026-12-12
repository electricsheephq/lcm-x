"""The gateway's /compress announces the compacted list before it ends the loaded agent's session (#3513)."""

from collections import Counter
import copy

import pytest

from tests.test_issue_3506_cold_compress import (  # noqa: F401
    SESSION, assert_summary, force, make, rows, start, turns,
)


def held_by_the_agent(view):
    """A loaded agent's own list: of its replies only the newest carries a time."""
    return [{k: v for k, v in row.items() if k != "timestamp" or row["role"] != "assistant" or i == len(view) - 1}
            for i, row in enumerate(view)]


def committed(view, tag):
    """The compacted list as Hermes stores it: every row has an id and a time."""
    return [{**row, "message_uid": row.get("message_uid") or f"{tag}-{i}",
             "timestamp": row.get("timestamp") or 1_700_050_000 + i} for i, row in enumerate(view)]


def chat(engine, view, new):
    """Hermes passes the whole list after every turn."""
    for end in range(2, len(new) + 1, 2):
        engine.ingest(copy.deepcopy(held_by_the_agent([*view, *new[:end]])))
    return [*view, *new]


def compress(engine, view, session, target, order, *, end_view=None):
    """One committed /compress with a loaded agent: the calls in the order of the gateway or of an automatic pass."""
    result = force(engine, copy.deepcopy(view))
    assert_summary(result)

    def end():
        engine.on_session_end(session, copy.deepcopy(held_by_the_agent(end_view or view)))

    if order == "automatic":
        end()
    start(engine, target, boundary_reason="compression", old_session_id=session)
    if order == "gateway":
        end()
    return committed(result, target)


def stored(engine):
    return Counter(row[0] for row in rows(engine, "messages", "content"))


@pytest.mark.parametrize("order", ["gateway", "automatic"])
@pytest.mark.parametrize("rotated", [False, True], ids=["in-place", "rotated"])
def test_each_message_is_stored_once(make, rotated, order):  # noqa: F811
    targets = ("s2", "s3") if rotated else (SESSION, SESSION)
    sent, view, session = [], [], SESSION
    engine = make()
    start(engine, context_length=128_000)
    for number, target in enumerate(targets):
        new = turns(12, f"part-{number}", 1_700_000_000 + 100_000 * number)
        view, sent = chat(engine, view, new), [*sent, *new]
        view = compress(engine, view, session, target, order)
        assert stored(engine) == Counter(row["content"] for row in sent), "after /compress"
        engine.shutdown()  # Hermes drops the agent; the next turn builds one
        engine, session = make(), target
        start(engine, session)
    new = turns(1, "last", 1_700_900_000)
    chat(engine, view, new)
    assert stored(engine) == Counter(row["content"] for row in [*sent, *new])


@pytest.mark.parametrize("rotated", [False, True], ids=["in-place", "rotated"])
def test_a_turn_that_only_the_end_brings_is_stored(make, rotated):  # noqa: F811
    engine = make()
    start(engine, context_length=128_000)
    view = chat(engine, [], turns(12, "first", 1_700_000_000))
    late = turns(1, "late", 1_700_100_000)
    compress(engine, view, SESSION, "s2" if rotated else SESSION, "gateway", end_view=[*view, *late])
    assert {row["content"] for row in [*view, *late]} <= stored(engine).keys()


def test_a_later_pass_does_not_commit_an_older_list(make):  # noqa: F811
    """Only the list of the latest compress() can be the one Hermes stored."""
    engine = make()
    start(engine, context_length=128_000)
    view = chat(engine, [], turns(12, "first", 1_700_000_000))
    assert_summary(force(engine, copy.deepcopy(view)))
    proof = engine._compress_commit_proof
    assert engine._boundary_commits(proof)
    engine._compress_calls += 1
    assert not engine._boundary_commits(proof)
    engine._compress_calls -= 1
    proof["consulted"] = True  # an ingest has already compared the host's list with it
    assert not engine._boundary_commits(proof)
