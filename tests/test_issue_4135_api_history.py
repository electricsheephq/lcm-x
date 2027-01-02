"""#4135: a client of Hermes' OpenAI-compatible API sends its whole chat with every request: texts only, without ids and
times, and without the tool calls and results it never saw. Each message stands in the store once.

The order of the calls is that of Hermes 1.1.2 and 1.0.8, seen on the real API server: a new agent and a new engine for
each request; over the trigger ``compress()`` first, with the client's list and the new question, which alone has an id
and a time; after the answer ``ingest()`` with the whole list. ``tests/test_real_host_api_history.py`` runs the real one.
"""
import itertools
import json
import time
import tracemalloc

import pytest

from hermes_lcm import compress_run, host_uid_emit
from hermes_lcm.client_history import client_rows, in_order
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_581_582_store_complete_survival import _covered, summaries as summaries

pytestmark = pytest.mark.issue(4135)


@pytest.fixture(autouse=True)
def ids_as_by_default(monkeypatch):
    monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)


class Server:
    """Hermes' API server: one session, a fresh agent per request."""

    def __init__(self, path, **config):
        path.mkdir(exist_ok=True)
        _state_db(path, [("S", None, None)])
        self.path, self.numbers, self.clock = path, itertools.count(1), 0.0
        self.config = {**dict(database_path=str(path / "lcm.db"), embeddings_enabled=False, temporal_rollups_enabled=False,
                              fresh_tail_count=6, leaf_chunk_tokens=1, threshold_full_sweep_enabled=False, survival_fit=False,
                              background_leaf_prep_enabled=False, background_merge_prep_enabled=False), **config}
        self.status = None

    def stamped(self, role, text, **more):
        self.clock = max(time.time(), self.clock + 1e-5)
        return dict(role=role, content=text, message_uid=f"uid-{next(self.numbers)}", timestamp=self.clock, **more)

    def request(self, messages, answer, *, tools=1, said=None, compact=False, call_id=None, ingest=True):
        """One request: the client's ``messages``, the last of them the question. What the client gets to see."""
        history = [dict(row) for row in messages[:-1]]
        question = self.stamped("user", messages[-1]["content"])
        turn = []
        for at in range(tools):
            name = call_id or f"call-{next(self.numbers)}"
            turn += [self.stamped("assistant", (said or "") if not at else "", tool_calls=[
                        dict(id=name, type="function", function=dict(name="read_file", arguments=json.dumps({"path": name})))]),
                     self.stamped("tool", f"result of {name}" + getattr(self, "padding", ""),
                                  tool_call_id=name, tool_name="read_file")]
        turn.append(self.stamped("assistant", answer))
        if ingest:
            engine = LCMEngine(config=LCMConfig(**self.config), hermes_home=str(self.path))
            try:
                engine.on_session_start("S", platform="api_server", context_length=48_000, conversation_id="conv")
                view = [*history, question]
                if compact:
                    view = engine.compress(view, current_tokens=40_000, force=True)
                    self.status = engine._last_compression_status
                    self.view = view
                    # Hermes saves the shortened list in place and gives every row of it an id and a time of its own.
                    view = [row if row.get("message_uid") and row.get("timestamp") else
                            {**self.stamped(row["role"], row["content"]), **{k: v for k, v in row.items() if k == "message_uid" and v}}
                            for row in view]
                engine.ingest([*view, *turn])
            finally:
                engine.shutdown()
        return " ".join(filter(None, [said, answer])) if said else answer

    def read(self, sql):
        engine = LCMEngine(config=LCMConfig(**self.config), hermes_home=str(self.path))
        try:
            engine.on_session_start("S", platform="api_server", context_length=48_000, conversation_id="conv")
            return sql(engine)
        finally:
            engine.shutdown()

    def rows(self):
        return self.read(lambda e: e._store.get_session_messages("S", limit=100_000))

    def stored(self):
        """The whole stored list; a call is ``+`` and its result ``=``."""
        return [row["content"] if row["role"] == "user" else
                (row["content"] or "") + "+" if row.get("tool_calls") else "=" if row["role"] == "tool" else row["content"]
                for row in self.rows()]


class Client:
    """A chat program: it holds the texts and nothing else."""

    def __init__(self, server, *, chat=()):
        self.server, self.chat = server, [dict(row) for row in chat]

    def ask(self, question, answer, **more):
        self.chat.append(dict(role="user", content=question))
        shown = self.server.request(self.chat, answer, **more)
        self.chat.append(dict(role="assistant", content=shown))
        return self


@pytest.fixture
def server(tmp_path):
    return Server(tmp_path / "home")


@pytest.mark.parametrize("mode", ["off", "shadow", "on"])
@pytest.mark.parametrize("tools", [(1, 1, 1, 1, 1), (0, 0, 1, 0, 0), (0,) * 5, (3, 0, 2, 0, 1)], ids=["all", "one", "none", "some"])
def test_each_message_is_stored_once(server, monkeypatch, mode, tools):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    client, wanted = Client(server), []
    for turn, calls in enumerate(tools):
        client.ask(f"q{turn}", f"a{turn}", tools=calls)
        wanted += [f"q{turn}", *["+", "="] * calls, f"a{turn}"]
        assert server.stored() == wanted


def test_equal_texts_are_each_stored(server):
    client, wanted = Client(server), []
    for turn in range(6):
        client.ask("yes", "done", tools=turn % 2)
        wanted += ["yes", *["+", "="] * (turn % 2), "done"]
        assert server.stored() == wanted


def test_a_stream_shows_the_texts_of_a_turn_as_one(server):
    client, wanted = Client(server), []
    for turn in range(4):
        client.ask(f"q{turn}", f"a{turn}", said=f"I look at file {turn}.")
        wanted += [f"q{turn}", f"I look at file {turn}.+", "=", f"a{turn}"]
        assert server.stored() == wanted


def test_a_call_id_that_comes_again_is_a_new_call(server):
    client = Client(server)
    for turn in range(3):
        client.ask(f"q{turn}", f"a{turn}", call_id="call_0")
    assert server.stored() == [x for turn in range(3) for x in (f"q{turn}", "+", "=", f"a{turn}")]


def turns(*names, tools=True):
    return [x for name in names for x in (f"q{name}", *(["+", "="] if tools else []), f"a{name}")]


def test_an_edited_answer_is_stored_once(server):
    client = Client(server).ask("q0", "a0").ask("q1", "a1").ask("q2", "a2")
    client.chat[1]["content"] = "a0 in other words"
    wanted = turns(0, 1, 2)
    client.ask("q3", "a3")
    wanted += ["a0 in other words", *turns(3)]
    assert server.stored() == wanted
    for turn in (4, 5):
        client.ask(f"q{turn}", f"a{turn}")
        wanted += turns(turn)
        assert server.stored() == wanted
    client.chat[1]["content"] = "a0 in third words"
    client.ask("q6", "a6").ask("q7", "a7")
    assert server.stored() == wanted + ["a0 in third words", *turns(6, 7)]


def test_an_edited_question_is_stored_once(server):
    client = Client(server).ask("q0", "a0").ask("q1", "a1").ask("q2", "a2")
    client.chat[2]["content"] = "q1 in other words"
    client.ask("q3", "a3").ask("q4", "a4").ask("q5", "a5")
    assert server.stored() == turns(0, 1, 2) + ["q1 in other words"] + turns(3, 4, 5)


def test_a_deleted_turn_adds_nothing(server):
    client = Client(server).ask("q0", "a0").ask("q1", "a1").ask("q2", "a2")
    del client.chat[2:4]
    client.ask("q3", "a3").ask("q4", "a4")
    assert server.stored() == turns(0, 1, 2, 3, 4)


def test_an_edit_stays_known_after_an_earlier_turn_disappears(server):
    client = Client(server).ask("q0", "a0").ask("q1", "a1").ask("q2", "a2")
    client.chat[5]["content"] = "changed"
    client.ask("q3", "a3")
    del client.chat[2:4]
    client.ask("q4", "a4")
    assert server.stored() == [*turns(0, 1, 2), "changed", *turns(3, 4)]


def test_a_question_asked_again_is_a_new_one(server):
    """Regenerate: the client takes the answer back and sends the same question."""
    client = Client(server).ask("q0", "a0").ask("yes", "done")
    del client.chat[2:]
    client.ask("yes", "done")
    assert server.stored() == [*turns(0), *["yes", "+", "=", "done"] * 2]
    client.ask("q2", "a2").ask("q3", "a3")
    assert server.stored() == [*turns(0), *["yes", "+", "=", "done"] * 2, *turns(2, 3)]


def test_two_branches_of_a_chat(server):
    client = Client(server).ask("q0", "a0").ask("q1", "a1").ask("q2", "a2").ask("q3", "a3")
    other = Client(server, chat=client.chat[:2])
    other.ask("q1b", "a1b").ask("q2", "a2b")
    client.ask("q4", "a4")
    other.ask("q3b", "a3b")
    client.ask("q5", "a5")
    assert server.stored() == [*turns(0, 1, 2, 3, "1b"), "q2", "+", "=", "a2b", *turns(4, "3b", 5)]


@pytest.mark.parametrize("mode", ["off", "shadow", "on"])
@pytest.mark.parametrize("calls", [0, 1, 2])
def test_new_stamps_keep_identical_opening_turns(server, monkeypatch, mode, calls):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    for _ in range(2):
        Client(server).ask("hi", "done", tools=calls, call_id="call_0" if calls == 2 else None)
    assert server.stored() == ["hi", *["+", "="] * calls, "done"] * 2


def test_two_clients_that_begin_alike(server):
    """Hermes derives the session from the first question, so both chats are one session."""
    one, two = Client(server).ask("hi", "hello"), Client(server).ask("hi", "good day")
    one.ask("yes", "one")
    two.ask("yes", "two")
    one.ask("yes", "three")
    two.ask("yes", "three")
    texts = [text for text in server.stored() if text not in "+="]
    assert texts == ["hi", "hello", "hi", "good day", "yes", "one", "yes", "two", "yes", "three", "yes", "three"]


def test_a_question_that_never_got_through_is_stored_later(server):
    """Hermes failed before LCM-X saw the turn. The client keeps its question, which has the words of an old one."""
    client = Client(server).ask("go on", "a0").ask("go on", "a1")
    client.chat += [dict(role="user", content="go on"), dict(role="assistant", content="Error: no connection")]
    client.ask("q2", "a2").ask("q3", "a3")
    assert server.stored() == ["go on", "+", "=", "a0", "go on", "+", "=", "a1", "go on", "Error: no connection", *turns(2, 3)]


def test_what_failed_twice_at_two_places_is_stored_twice(server):
    failed = [dict(role="user", content="go on"), dict(role="assistant", content="Error")]
    client = Client(server).ask("q0", "a0").ask("q1", "a1")
    other = Client(server, chat=client.chat[:2])
    client.chat += failed
    client.ask("q2", "a2")
    other.chat += failed
    other.ask("q3", "a3")
    wanted = [*turns(0, 1), "go on", "Error", *turns(2), "go on", "Error", *turns(3)]
    assert server.stored() == wanted
    client.ask("q4", "a4")
    other.ask("q5", "a5")
    assert server.stored() == wanted + turns(4, 5)


def test_an_edited_chat_that_is_answered_anew(server):
    """The edited text came with q2. Now that question is gone, and the chat begins as it did: nothing more is stored."""
    client = Client(server).ask("q0", "a0").ask("q1", "a1")
    client.chat[1]["content"] = "a0 in other words"
    client.ask("q2", "a2")
    del client.chat[4:]
    client.ask("q2", "a2b").ask("q3", "a3")
    assert server.stored() == [*turns(0, 1), "a0 in other words", *turns(2), "q2", "+", "=", "a2b", *turns(3)]


def test_an_empty_answer_and_one_that_looks_like_a_summary(server):
    pasted = "[Recent Summary (d0, node 7)]\nold notes\n[Expand for details: notes]"
    client, wanted = Client(server), []
    for turn, text in enumerate(("", pasted, "a2", "a3")):
        client.ask(f"q{turn}", text)
        wanted += [f"q{turn}", "+", "=", text]
        assert server.stored() == wanted
    client.chat += [dict(role="user", content="q4"), dict(role="assistant", content="")]
    client.ask("q5", "a5").ask("q6", "a6")
    assert server.stored() == [*wanted, "q4", "", *turns(5, 6)]


def test_a_picture_is_stored_once(server):
    picture = [dict(type="text", text="what is this?"), dict(type="image_url", image_url=dict(url="data:image/png;base64," + "QUJD" * 3000))]
    Client(server).ask("q0", "a0").ask(picture, "a cat").ask("q2", "a2").ask("q3", "a3")
    stored = server.stored()
    assert "what is this?" in stored[4]
    assert stored == [*turns(0), stored[4], "+", "=", "a cat", *turns(2, 3)]


def test_rows_left_out_by_a_pattern(tmp_path):
    pytest.importorskip("regex")  # without it LCM-X applies no patterns
    server = Server(tmp_path / "home", ignore_message_patterns=["^/status"])
    client = Client(server).ask("q0", "a0").ask("/status", "all is well").ask("q1", "a1").ask("q2", "a2").ask("q3", "a3")
    assert client.chat[2]["content"] == "/status"
    stored = server.stored()
    assert "/status" not in stored and stored[-4:] == turns(3)
    assert [stored.count(text) for text in ("q0", "a0", "q1", "a1", "q2", "a2")] == [1] * 6


def test_a_question_joined_to_one_that_failed(server):
    """Hermes joins two questions that follow each other into one row without id and time. It holds the new question."""
    client = Client(server).ask("q0", "a0")
    for turn in range(2):
        history = [*client.chat, dict(role="user", content="go on\n\ngo on")]
        engine = LCMEngine(config=LCMConfig(**server.config), hermes_home=str(server.path))
        try:
            engine.on_session_start("S", platform="api_server", context_length=48_000, conversation_id="conv")
            engine.ingest([*history, server.stamped("assistant", "done")])
        finally:
            engine.shutdown()
        client.chat = [*history, dict(role="assistant", content="done")]
    client.ask("q1", "a1")
    assert server.stored() == [*turns(0), *["go on\n\ngo on", "done"] * 2, *turns(1)]


def test_joined_history_is_known_only_when_both_parts_are_known(server):
    client = Client(server).ask("q0", "a0").ask("q1", "a1").ask("q2", "a2")
    client.chat[:3] = [dict(role="user", content="q0\n\nq1")]
    client.ask("q3", "a3")
    assert server.stored() == turns(0, 1, 2, 3)
    client.chat[0]["content"] = "edit\n\nq1"
    client.ask("q4", "a4").ask("q5", "a5")
    assert server.stored() == [*turns(0, 1, 2, 3), "edit\n\nq1", *turns(4, 5)]


def test_a_chat_begun_elsewhere(server):
    client = Client(server).ask("q0", "a0")
    client.chat = [client.chat[0], client.chat[1], *[dict(role=role, content=text) for _ in range(2)
                                                     for role, text in (("user", "yes"), ("assistant", "done"))]]
    client.ask("q1", "a1").ask("yes", "done").ask("q2", "a2")
    assert server.stored() == [*turns(0), *["yes", "done"] * 2, *turns(1), "yes", "+", "=", "done", *turns(2)]


def test_a_store_that_already_has_copies_gets_no_more(server):
    client = Client(server).ask("q0", "a0").ask("q1", "a1")
    def copies(engine):  # as v0.34.3 left them
        with engine._store._conn:
            engine._store._conn.execute(
                "INSERT INTO messages (session_id, source, conversation_id, role, content, timestamp, token_estimate, ingested_at) "
                "SELECT session_id, source, conversation_id, role, content, timestamp, token_estimate, ingested_at FROM messages "
                "WHERE role = 'user' OR role = 'assistant' AND content != '' ORDER BY store_id")
    server.read(copies)
    before = server.stored()
    client.ask("q2", "a2").ask("q3", "a3")
    assert server.stored() == before + turns(2, 3)


@pytest.mark.parametrize("edit", [False, True])
def test_two_compactions_and_what_the_client_still_sends(server, summaries, edit):
    client = Client(server)
    for turn in range(8):
        client.ask(f"q{turn}", f"a{turn}" + " amber" * 200)
    answers = {text[:2]: text for text in server.stored() if text[:1] == "a"}
    wanted = server.stored()
    for turn in range(8, 14):
        if edit and turn == 9:
            client.chat[7]["content"] = "edited" + " birch" * 200
            wanted += [client.chat[7]["content"]]
        client.ask(f"q{turn}", f"a{turn}" + " amber" * 200, compact=turn not in (8, 11))
        assert server.status in (None, "compacted")
        wanted += [f"q{turn}", "+", "=", f"a{turn}" + " amber" * 200]
        assert server.stored() == wanted
    assert answers and server.read(_covered)


def test_only_a_clients_list_is_read_as_one():
    plain, host = dict(role="user", content="x"), dict(role="user", content="x", message_uid="u", timestamp=5.0)
    answer = {**host, "role": "assistant"}
    assert client_rows([plain, host]) == 1
    assert client_rows([plain, dict(plain, role="assistant"), plain, answer]) == 2  # the joined question is the turn's own
    for other in ([], [plain], [host], [plain, {**plain, "timestamp": 5.0}], [plain, {**plain, "message_uid": "u"}],
                  [dict(role="system", content="x"), plain, host], [dict(role="tool", content="x"), host],
                  [dict(plain, role="assistant", tool_calls=[{"id": "c"}]), host], [plain, answer]):
        assert client_rows(other) == 0


def test_a_plain_prefix_on_another_platform_keeps_the_old_matcher(server):
    Client(server).ask("hi", "hello")
    messages = [dict(role="user", content="hi"), dict(role="assistant", content="hello"), server.stamped("user", "hi")]

    def check(engine):
        for platform in ("cli", "telegram", "acp", "subagent", "import"):
            engine._session_platform = platform
            assert engine._client_history(messages, messages, [False] * len(messages)) is None

    server.read(check)


def test_in_order_finds_as_many_as_any_way_could():
    import random
    for seed in range(400):
        rng = random.Random(seed)
        wanted = [rng.choice("abcd") for _ in range(rng.randrange(9))]
        stored = [set(rng.sample("abcd", rng.choice((1, 1, 2)))) for _ in range(rng.randrange(9))]
        pairs = in_order(wanted, stored)
        best = [[0] * (len(stored) + 1) for _ in range(len(wanted) + 1)]
        for i, j in itertools.product(range(len(wanted)), range(len(stored))):
            best[i + 1][j + 1] = max(best[i][j + 1], best[i + 1][j], best[i][j] + (wanted[i] in stored[j]))
        assert len(pairs) == best[-1][-1]
        assert all(wanted[i] in stored[j] for i, j in pairs.items())
        assert [pairs[i] for i in sorted(pairs)] == sorted(set(pairs.values()))


@pytest.mark.parametrize("join_questions", [False, True])
def test_a_stream_is_compacted_with_every_row_of_its_turn(server, summaries, join_questions):
    server.config.update(leaf_chunk_tokens=1200, fresh_tail_count=4)
    client = Client(server)
    for n in range(12):
        if join_questions and n == 7:
            client.chat[:3] = [dict(role="user", content="q0\n\nq1")]
        client.ask(f"q{n}", f"a{n}" + " amber" * 300, said=f"looking {n}", compact=n >= 7)
        if n < 7:
            continue
        covered = server.read(_covered)
        assert server.status == "compacted"
        assert covered and sorted(covered) == list(range(1, max(covered) + 1))
        assert max(covered) <= (n - 2) * 4 + 1
        assert max(covered) % 4 in (0, 1)  # no cut between the first words, call result and final words
        assert len(server.rows()) == 4 * (n + 1)


def test_a_client_row_keeps_its_place_even_in_a_slice(server, summaries, monkeypatch):
    server.config.update(leaf_chunk_tokens=1200, fresh_tail_count=4)
    client = Client(server)
    for n in range(8):
        client.ask(f"q{n}", "same" + " amber" * 200, said=f"looking {n}")
    client.chat[:3] = [dict(role="user", content="q0\n\nq1")]
    observed = []
    original = LCMEngine._get_store_id_map_for_messages

    def observe(engine, messages, *args, **kwargs):
        mapped = original(engine, messages, *args, **kwargs)
        if len(messages) in (15, 17) and messages[0].get("content") == "q0\n\nq1":
            observed.append([mapped.get(id(row)) for row in messages[:2]])
            expected = 8 if len(messages) == 15 else None
            assert original(engine, messages[1:2]).get(id(messages[1])) == expected
            # With ids on, a caller passes the placeholder rows it holds as a dict.
            assert original(engine, [*messages[:2], messages[-1]], exclude_store_ids={8: "held"}).get(id(messages[1])) is None
            spans = compress_run.client_spans(engine)
            assert [spans[id(row)] for row in messages[:2]] == [(1, 5), (6, 8)]
        return mapped

    monkeypatch.setattr(LCMEngine, "_get_store_id_map_for_messages", observe)
    client.ask("q8", "a8", compact=True)
    assert [5, 8] in observed
    assert 8 in server.read(_covered)
    client.ask("q9", "a9", compact=True)
    assert [None, None] in observed  # the same rows now stand under a summary


@pytest.mark.parametrize("stream", [False, True])
def test_one_early_edit_keeps_the_summary_in_view(server, summaries, stream):
    server.config.update(leaf_chunk_tokens=4000, fresh_tail_count=4,
                         threshold_full_sweep_enabled=True, survival_fit=True)
    client = Client(server)
    for n in range(16):
        if n == 7:
            client.chat[3]["content"] = "changed"
        client.ask(f"q{n}", f"a{n}" + " amber birch cedar" * 500, said=f"look {n}" if stream else None, compact=n >= 8)
        if n >= 8:
            assert any("Earlier turns." in row["content"] for row in server.view)
            assert server.view[-1]["content"] == f"q{n}"
    assert max(server.read(_covered)) > 33
    assert len(server.rows()) == 65


def test_a_stream_larger_than_one_leaf_makes_progress(server, summaries):
    server.config.update(leaf_chunk_tokens=40_000, fresh_tail_count=24,
                         threshold_full_sweep_enabled=True, survival_fit=True)
    server.padding = " amber birch cedar" * 500
    client = Client(server).ask("q0", "answer", tools=30, said="checking")
    server.padding = ""
    for n in range(1, 15):
        client.ask(f"q{n}", f"a{n}")
    last = 0
    for n in range(15, 19):
        client.ask(f"q{n}", f"a{n}", compact=True)
        covered = server.read(_covered)
        assert sorted(covered) == list(range(1, max(covered) + 1))
        assert max(covered) > last
        last = max(covered)
        if last < 62:
            assert any(row["content"] == "checking answer" for row in server.view)
    assert last >= 62
    server.padding = " amber birch cedar" * 500  # and it goes on behind the long turn
    for n in range(19, 27):
        client.ask(f"q{n}", f"a{n}", tools=4, compact=True)
    assert max(server.read(_covered)) > 62


def test_only_blanks_at_stream_joints_are_ignored(server):
    client = Client(server).ask("q0", "two  words", said="a\n\nb")
    client.chat[1]["content"] = "a\n\nb\n\n\n  two  words"
    client.ask("q1", "a1")
    assert server.stored() == ["q0", "a\n\nb+", "=", "two  words", *turns(1)]
    client.chat[1]["content"] = "a\n\nb\n\n\n  two words"
    client.ask("q2", "a2")
    assert server.stored()[-5:] == [client.chat[1]["content"], *turns(2)]


def test_turn_read_again_after_enabling_ids(server, monkeypatch):
    rows = [server.stamped("user", "hi"), server.stamped("assistant", "done")]
    for mode in ("off", "shadow", "shadow"):
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
        server.read(lambda e: e.ingest([dict(row) for row in rows]))
    assert server.stored() == ["hi", "done"]


def test_a_failed_question_over_the_trigger_does_not_repeat_the_history(server, summaries):
    server.config.update(leaf_chunk_tokens=1200, fresh_tail_count=4)
    client = Client(server)
    for n in range(9):
        client.ask(f"q{n}", f"a{n}" + " amber" * 300)
    original = server.stored()
    def ask(engine):
        question = server.stamped("user", "next")
        view = engine.compress([*client.chat, dict(role="user", content="failed"), question],
                               current_tokens=40_000, force=True)
        assert any("Earlier turns." in row["content"] for row in view)
        assert [row["content"] for row in view[-2:]] == ["failed", "next"]
        joined = server.stamped("user", "failed\n\nnext", _absorbed_message_uids=[question["message_uid"]])
        engine.ingest([*view[:-2], joined, server.stamped("assistant", "done")])

    server.read(ask)
    assert server.stored() == [*original, "failed", "next", "done"]


def test_a_partial_paragraph_match_leaves_the_other_answer_free(server):
    client = Client(server).ask("q0", "a0").ask("q1", "a1")
    client.chat[1]["content"] = "changed\n\na1"
    client.chat[2]["content"] = "new question"
    client.ask("q2", "a2").ask("q3", "a3")
    assert server.stored() == [*turns(0, 1), "changed\n\na1", "new question", *turns(2, 3)]


def test_a_short_chat_in_a_big_shared_session_needs_little_memory():
    """Everybody who begins with the same words shares one session of the API server."""
    stored = [{("user", f"text {n}")} for n in range(20_000)]
    wanted = [("user", "text 5"), ("user", "edited"), ("user", "text 19000")]
    tracemalloc.start()
    try:
        assert in_order(wanted, stored) == {0: 5, 2: 19_000}
        assert tracemalloc.get_traced_memory()[1] < 2_000_000
    finally:
        tracemalloc.stop()
