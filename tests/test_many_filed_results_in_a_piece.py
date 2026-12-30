"""The large tool results in a prepared piece are read by its summary, also many in a row (#3997).

The results are kept in files; a summary gets the start and the end of each. All of them share an eighth of its input."""

import json
import random
import re
from copy import deepcopy
from types import SimpleNamespace

import pytest

from tests.date_settings import PLAIN_SUMMARIES

from hermes_lcm import host_uid_emit, leaf_prep, tokens
from hermes_lcm.summary_input_clip import externalized_preview, share_previews
from tests.test_787_slice1_background_leaf_prep import _engine, _frontier, _turn_end
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider
from tests.test_host_uid_shadow import _state_db

REAL = tokens.count_tokens
NOW = 790_000  # of 1,000,000, just below the trigger: the worker prepares everything there is
JAPANESE = "\u8a18\u61b6\u306e\u8981\u7d04\u3092\u4f5c\u308b"
PIXEL = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
WORDS = "alpha beta gamma delta epsilon "


def _text(number, chars=13_000, quote=""):
    head = f"RESULT{number:03d}BEGINS here. {quote} "
    return head + WORDS * ((chars - len(head)) // len(WORDS)) + f" RESULT{number:03d}ENDS"


def _call(*names):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": name, "type": "function", "function": {"name": "read", "arguments": json.dumps({"path": f"notes/{name}.txt"})}}
        for name in names]}


def _result(name, text):
    return {"role": "tool", "content": text, "tool_call_id": name, "tool_name": "read"}


def _row(count, **options):
    return [message for n in range(1, count + 1) for message in (_call(f"c{n}"), _result(f"c{n}", _text(n, **options)))]


def _group(count, first=1):
    names = [f"c{n}" for n in range(first, first + count)]
    return [_call(*names), *(_result(name, _text(n)) for n, name in enumerate(names, first))]


def _turns(count, start=0):
    return [message for n in range(start, start + count) for message in (
        {"role": "user", "content": f"[T{n}] user turn " + WORDS * 100}, {"role": "assistant", "content": f"reply to T{n} " + WORDS * 100})]


def _ids(tmp_path, monkeypatch, mode):
    """The host's message ids: none, or on every message with LCM_HOST_MESSAGE_UID as shipped, on or off."""
    if mode == "none":
        return
    if mode != "shipped":
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    _state_db(tmp_path, [("S", None, None)])


@pytest.fixture
def chat(tmp_path, provider, monkeypatch):
    """Stores a list, lets the worker prepare it and compacts. Replies are as long as a real model's (1,943 tokens)."""
    engines = []
    monkeypatch.setattr(tokens, "count_tokens", REAL)  # as the size of the previews is counted

    def play(rows, *, ids="none", before=None, between=None, turns=80, route=None, window=1_000_000, **settings):
        settings = {**PLAIN_SUMMARIES, "leaf_chunk_tokens": 24_000, "context_threshold": 0.8,
                    "l3_truncate_tokens": 512, "fresh_tail_count": 4,
                    "embeddings_enabled": False, "large_output_externalization_enabled": True,
                    "large_output_externalization_path": str(tmp_path / "payloads"), **settings}
        _ids(tmp_path, monkeypatch, ids)
        prompts, counters = [], leaf_prep._LEAF_PREP.counters

        def answer(prompt):
            prompts.append(prompt)
            if route and REAL(prompt) > route:
                raise RuntimeError("maximum context length exceeded")
            return f"Summary no. {len(prompts)}." + " word" * 1_923 + "\nExpand for details about: turns"

        provider.result = answer
        engine = _engine(tmp_path, window=window, **settings)
        engines.append(engine)
        head = [{"role": "system", "content": "system prompt"}]
        if before is not None:  # a first result whose mark the others can quote
            head += [_call("first"), _result("first", _text(999)), {"role": "assistant", "content": "done"}]
            engine.ingest(head)
            rows = before(_stored_text(engine, "first"))
        view = [*head, {"role": "user", "content": "please read these"}, *rows, *_turns(turns)]
        if ids != "none":
            view = [{**message, "message_uid": f"synthetic-{n}"} for n, message in enumerate(view)]
        _turn_end(engine, view, tokens_now=NOW * window // 1_000_000)
        if between is not None:
            view = between(engine, view) or view
            engine = engines[-1]
            counters = leaf_prep._LEAF_PREP.counters
        out = engine.compress(view, current_tokens=int(window * settings["context_threshold"]) + 10_000)
        text = json.dumps([message.get("content") for message in out])
        kept = [prompts[int(n) - 1] for node in engine._dag.get_session_nodes("S", limit=1_000)
                for n in re.findall(r"Summary no\. (\d+)\.", node.summary)] + [text]
        numbers = sorted({int(n) for message in rows for n in re.findall(r"RESULT(\d+)BEGINS", str(message["content"]))})
        return SimpleNamespace(
            unread=[n for n in numbers if not any(f"RESULT{n:03d}BEGINS" in p and f"RESULT{n:03d}ENDS" in p for p in kept)],
            background=provider.on("lcm-leaf-prep"), waited=provider.on("MainThread"), used=counters["promoted"],
            refused=counters["rejected_host_unit_split"], prompts=prompts, most=max(map(REAL, prompts)), engine=engine,
            excerpts=[text for prompt in prompts for text in re.findall(r"\[preview: .*?ENDS\]", prompt)])
    play.engines = engines
    yield play
    for engine in engines:
        engine.shutdown()


def _stored_text(engine, name):
    return engine._store.connection.execute(
        "SELECT content FROM messages WHERE tool_call_id = ? AND role = 'tool'", (name,)).fetchone()[0]


def _good(seen):
    assert (seen.unread, seen.waited, seen.refused) == ([], 0, 0) and seen.used


@pytest.mark.parametrize("ids", ["none", "shipped", "on", "off"])
@pytest.mark.parametrize("quote", [False, True], ids=["plain", "with a quoted mark"])
@pytest.mark.parametrize("count", [12, 13, 20, 40])
def test_every_result_in_a_row_is_read(chat, count, quote, ids):
    seen = chat(_row(count), ids=ids, before=(lambda mark: _row(count, quote=mark)) if quote else None)
    _good(seen)
    assert min(map(len, seen.excerpts)) > 900 and seen.background <= 6 and seen.most < 28_000


@pytest.mark.parametrize("ids", ["none", "on"])
@pytest.mark.parametrize("count", [20, 40, 100])
def test_one_message_with_many_calls(chat, count, ids):
    """It can't be split."""
    seen = chat(_group(count), ids=ids)
    _good(seen)
    assert min(map(len, seen.excerpts)) > 700


def test_a_compaction_in_front_reads_them_all_too(chat):
    assert chat(_group(40), background_leaf_prep_enabled=False).unread == []


@pytest.mark.parametrize(("chunk", "count", "least"), [(20_000, 100, 900), (8_000, 13, 900), (8_000, 20, 800), (8_000, 100, 300)])
def test_a_smaller_chunk(chat, chunk, count, least):
    seen = chat(_row(count), leaf_chunk_tokens=chunk)
    _good(seen)
    assert min(map(len, seen.excerpts)) > least and seen.most < chunk * 9 / 8 + 1_000


@pytest.mark.parametrize(("count", "least"), [(13, 900), (40, 800), (100, 600)])
def test_japanese_results(chat, monkeypatch, count, least):
    """Their excerpts are four times as many tokens. Without a tokenizer a text is counted by its share of such letters, so the
    parts are what counts: the whole prompt, mostly Latin around them, would come out a quarter too high."""
    monkeypatch.setitem(globals(), "WORDS", JAPANESE)
    seen = chat(_row(count))
    _good(seen)
    assert min(map(len, seen.excerpts)) > least
    assert max(sum(map(REAL, prompt.splitlines())) for prompt in seen.prompts) < 28_500


def test_a_piece_is_not_too_short_for_its_summary(chat, monkeypatch):
    """Nine of these fill a chunk of 8,000, but their rows are shorter than the summary: it would be refused every time."""
    monkeypatch.setitem(globals(), "WORDS", JAPANESE)
    _good(chat(_row(40), leaf_chunk_tokens=8_000))


def test_a_large_group_takes_the_few_rows_before_it_along(chat):
    _good(chat([*_row(8), *_group(100, first=9)]))


def test_a_group_larger_than_the_chunk_is_not_made_larger(chat):
    """The rows in front of it are enough for a summary of their own."""
    seen = chat([*_turns(2, start=100), *_row(1), *_group(100, first=2)], leaf_chunk_tokens=8_000)
    assert [prompt.count("[TOOL RESULT") for prompt in seen.prompts[:2]] == [1, 100] and seen.most < 9_500 and not seen.waited


def test_time_stamps_take_their_part_of_the_room(chat):
    seen = chat(_group(100), summary_input_stamps=True, summary_prompt_version=5)
    _good(seen)
    assert seen.most < 27_700  # 28,232 if they weren't counted


def test_a_small_window(chat):
    """There a chunk is at most 40 % of the window: 22,000 tokens."""
    seen = chat(_group(100), window=55_000, context_threshold=0.9)
    _good(seen)
    assert seen.most < 25_500


@pytest.mark.parametrize("count", [70, 71, 72, 73])
def test_it_does_not_end_between_two_questions(chat, count):
    """Hermes joins them, and such a piece would be refused (#3986)."""
    rows = [message for n in range(40) for message in (
        {"role": "user", "content": f"question {n}, no answer " + WORDS * 60}, {"role": "user", "content": f"question {n} again " + WORDS * 60},
        {"role": "assistant", "content": f"answer {n}"})]
    ends = []

    def look(engine, _view):
        stored = {row["store_id"]: row["role"] for row in engine._store.get_session_messages("S", limit=100_000)}
        ends.extend((stored[last], stored[last + 1]) for leaf in leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))
                    if (last := leaf.covered_store_ids[-1]))

    chat([*_row(count), *rows], between=look)
    assert ends and ("user", "user") not in ends


def test_too_many_calls_in_one_message_for_a_small_chunk(chat):
    """What is left: the rows of 100 calls alone fill a chunk of 8,000, so only the eighth is there for them."""
    seen = chat(_group(100), leaf_chunk_tokens=8_000)
    assert 0 < len(seen.unread) <= 60 and seen.unread == [*range(1, len(seen.unread) + 1)] and seen.waited == 0


def test_a_route_that_refuses_large_inputs_gets_smaller_ones_until_one_fits(chat):
    """The retry keeps an eighth for previews. Later pieces remember the refusal on this route."""
    route = 17_000
    seen = chat(_row(40), route=route)
    assert seen.used and not seen.refused
    sizes = [REAL(prompt) for prompt in seen.prompts]
    after_a_refusal = [(size, later) for size, later in zip(sizes, sizes[1:]) if size > route]
    assert sizes[0] > route and seen.background > 3  # also tried a piece after the rescue
    assert max(sizes[2:]) <= route  # after the first piece's detailed and short prompts
    assert all(later < size for size, later in after_a_refusal)


@pytest.mark.parametrize("settings", [
    {"summary_input_stamps": True, "summary_prompt_version": 5}, {"dynamic_leaf_chunk_enabled": True, "dynamic_leaf_chunk_max": 48_000},
    {"threshold_full_sweep_enabled": False},
], ids=["time stamps", "larger chunks", "no full sweep"])
def test_other_ways_to_size_a_chunk(chat, settings):
    seen = chat(_row(100), **settings)
    _good(seen)
    assert seen.background == (3 if "dynamic_leaf_chunk_max" in settings else 6)
    assert max(REAL(prompt) for prompt in seen.prompts if "[preview: RESULT" in prompt) < (
        46_000 if "dynamic_leaf_chunk_max" in settings else 27_500)  # 46,877, 25,968 and 27,114 when most of them stayed unread
    assert min(map(len, seen.excerpts)) > 900


def test_short_results_and_pictures_between_them(chat):
    picture = [{"type": "text", "text": "what the camera saw"}, {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PIXEL}"}}]
    rows = []
    for n in range(1, 31):
        rows += [_call(f"c{n}"), _result(f"c{n}", _text(n)), _call(f"s{n}"), _result(f"s{n}", f"small result {n}")]
        if n % 5 == 0:
            rows += [_call(f"p{n}"), _result(f"p{n}", picture), {"role": "user", "content": picture}, {"role": "assistant", "content": "seen"}]
    _good(chat(rows))


def test_a_list_that_shows_marks_already(chat):
    def marks(engine, view):
        return [{**m, "content": _stored_text(engine, m["tool_call_id"])} if m["role"] == "tool" else m for m in view]

    seen = chat(_row(40), between=marks)  # so short a list that the pass wants one leaf more than was prepared
    assert (seen.unread, seen.refused) == ([], 0) and seen.used and seen.waited <= 1


@pytest.mark.parametrize("prepared_before", [False, True], ids=["prepared by this version", "by the one before"])
def test_pieces_from_before_an_update_are_used_after_a_restart(chat, tmp_path, monkeypatch, prepared_before):
    def restart(engine, _view):
        settings = {key: getattr(engine._config, key) for key in (
            "leaf_chunk_tokens", "context_threshold", "l3_truncate_tokens", "fresh_tail_count", "embeddings_enabled",
            "large_output_externalization_enabled", "large_output_externalization_path")}
        engine.shutdown()
        undo.undo()
        monkeypatch.setattr(leaf_prep, "_LEAF_PREP", leaf_prep._LeafPrep())
        chat.engines.append(_engine(tmp_path, window=1_000_000, **settings))

    with pytest.MonkeyPatch.context() as undo:
        if prepared_before:
            undo.setattr(leaf_prep, "count_tokens", lambda text: 0 if text.startswith("\n[preview") else REAL(text))
            undo.setattr(leaf_prep, "share_previews", lambda previews, *_: previews)
        seen = chat(_row(40), between=restart)
    assert (seen.waited, seen.refused) == (0, 0) and seen.used


def test_a_worker_that_knows_the_sizes_makes_the_same_pieces(chat, monkeypatch):
    chains = []

    def again(engine, view):
        for worker in (leaf_prep._LEAF_PREP, leaf_prep._LeafPrep()):
            monkeypatch.setattr(leaf_prep, "_LEAF_PREP", worker)
            leaf_prep.prep_file.clear(engine._store.db_path)
            worker._cache.clear()
            _turn_end(engine, view, tokens_now=NOW)
            chains.append([leaf.covered_store_ids for leaf in leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))])

    chat(_row(100), between=again)
    assert chains[0] == chains[1] and len(chains[0]) > 1


def _long(role, size, name):
    time = {"timestamp": 1_790_000_000.0 + size} if role == "user" else {}  # Hermes keeps it on questions
    return {"role": role, **time, "content": f"{name} " + ("alpha beta gamma delta epsilon " * size)[:4 * size - 60]}


@pytest.mark.parametrize("words", ["latin", "japanese"])
def test_no_piece_is_cut_too_short_in_front_of_a_long_answer(chat, monkeypatch, words):
    """The place where the excerpts are full has no boundary with enough in front of it: only the few rows of the results."""
    if words == "japanese":
        monkeypatch.setitem(globals(), "WORDS", JAPANESE)
    made = []

    def again(engine, view):
        made.append(len(leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))))
        view = [*view, *_turns(2, start=900)]
        _turn_end(engine, view, tokens_now=NOW + 2_000)
        made.append(len(leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))))
        return view

    seen = chat([*_row(6), _long("user", 4_000, "a long question"), _long("assistant", 15_000, "a long answer")],
                leaf_chunk_tokens=20_000, between=again)
    _good(seen)
    assert made[0] and made[1] >= made[0] and "a long answer" in seen.prompts[0]


@pytest.mark.parametrize(("chunk", "one", "two"), [(8_000, 3_500, 3_500), (20_000, 4_000, 14_500)])
@pytest.mark.parametrize("words", ["latin", "japanese"])
def test_no_piece_ends_between_two_long_questions(chat, monkeypatch, words, chunk, one, two):
    """Hermes joins them in its list, so the piece would be refused."""
    if words == "japanese":
        monkeypatch.setitem(globals(), "WORDS", JAPANESE)
    ends = []

    def joined(engine, view):
        ends.extend(leaf.covered_store_ids[-1] for leaf in leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine)))
        at = next(n for n, message in enumerate(view) if str(message["content"]).startswith("the first question"))
        first, second = view[at:at + 2]
        ends.append(-at - 1)  # the first question's row
        return [*view[:at], {**first, "content": f"{first['content']}\n\n{second['content']}",
                             "_absorbed_message_uids": [second["message_uid"]]}, *view[at + 2:]]

    seen = chat([*_row(6), {"role": "assistant", "content": "that is what they say"}, _long("user", one, "the first question"), _long("user", two, "the second question"),
                 {"role": "assistant", "content": "a short answer"}], ids="shipped", leaf_chunk_tokens=chunk, between=joined)
    assert len(ends) > 1 and -ends[-1] not in ends
    assert (seen.unread, seen.refused) == ([], 0) and seen.used >= 4  # and used in Hermes' joined form


def _talk(size, name):
    return [_long("user", size, f"question {name}"), _long("assistant", size, f"answer {name}")]


@pytest.mark.parametrize("blocks", [[(3, 3)], [(3, 2)], [(3, 2), (3, 3)], [(3, 3), (4, 3), (2, 2)]],
                         ids=["the last", "all but the first", "the second alone, then the last", "three times"])
@pytest.mark.parametrize("ids", ["none", "shipped", "on"])
def test_results_that_are_stored_after_the_next_question(chat, blocks, ids):
    """Hermes' list has them at their call, so a piece that ends before that question would be refused, and all behind it."""
    stored, listed, first = [], [], 1
    for block, (count, since) in enumerate(blocks):  # its results from this one on come late
        group = _group(count, first=first)
        first += count
        before, after = [*_talk(8_000, f"before {block}"), _long("user", 100, f"read {block}")], _talk(6_000, f"after {block}")
        after[0] = _long("user", 400, f"next {block}")
        late = group[since:since + 1] if len(blocks) == 2 else group[since:]
        stored += [*before, *(message for message in group if message not in late), *after, *late]
        listed += [*before, *group, *after]

    def order(_engine, view):
        start = next(n for n, message in enumerate(view) if str(message["content"]).startswith("question before 0"))
        shown = {(message["role"], str(message["content"]), message.get("tool_call_id")): message for message in view[start:start + len(stored)]}
        shown.update({("call", message["tool_calls"][0]["id"]): message for message in view[start:start + len(stored)] if message.get("tool_calls")})
        return [*view[:start], *(
            shown["call", message["tool_calls"][0]["id"]] if message.get("tool_calls")
            else shown[message["role"], str(message["content"]), message.get("tool_call_id")] for message in listed), *view[start + len(stored):]]

    seen = chat(stored, ids=ids, leaf_chunk_tokens=20_000, between=order)
    assert (seen.unread, seen.refused) == ([], 0) and seen.used >= 4


@pytest.mark.parametrize("again", [False, True], ids=["", "and its id is used again later"])
def test_a_call_that_never_gets_its_result_holds_nothing_back(chat, again):
    """A turn was killed. A piece may still end in front of the next question."""
    ends = []

    def look(engine, _view):
        ends.extend(leaf.covered_store_ids[-1] for leaf in leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine)))
        ends.append(next(row["store_id"] for row in engine._store.get_session_messages("S", limit=100) if str(row["content"]).startswith("next")))

    chat([*_talk(8_000, "one"), _long("user", 100, "read"), *_group(3)[:-1], {"role": "assistant", "content": "stopped"},
          _long("user", 400, "next"), _long("assistant", 6_000, "answer"), *_talk(3_000, "two"),
          *([_call("c3"), _result("c3", "a short one")] if again else [])], leaf_chunk_tokens=20_000, between=look)
    assert ends[0] == ends[-1] - 1


def _drawn(rng, monkeypatch):
    """Messages of 10 to 16,000 tokens, some of one role in a row, and up to 40 large results in separate or common calls."""
    rows, left, name = [], rng.randint(0, 40), 0
    for n in range(rng.randint(20, 45)):
        role = rng.choice(["user", "assistant"])
        rows.append(_long(role, max(20, int(10 * 1_600 ** rng.random())), f"message {n}"))
        while left and rng.random() < 0.6:
            many = min(left, rng.choice([1, 1, 1, 2, 5, 20]))
            monkeypatch.setitem(globals(), "WORDS", rng.choice([JAPANESE, "alpha beta gamma delta epsilon "]))
            rows += _group(many, first=name + 1)
            left, name = left - many, name + many
    return [{"role": "system", "content": "system prompt"}, *rows, *_turns(30)]


def _joined_behind(view):
    """Rows behind which Hermes joins the next one: two questions in a row, or a message sent into a turn."""
    found, sent = set(), False
    for at in reversed(range(1, len(view) - 1)):
        role, after = view[at]["role"], view[at + 1]["role"]
        sent = after != "user" and (sent or role == after == "assistant")
        if sent or role == after == "user":
            found.add(at)
    return found


@pytest.mark.parametrize("first", range(0, 40, 10))
def test_every_piece_ends_well_or_where_it_did_before(tmp_path, monkeypatch, provider, first):
    """Drawn chats. A piece ends sooner only at a boundary with twice the summary's length in front of it."""
    monkeypatch.setattr(tokens, "count_tokens", REAL)
    provider.result = "Earlier.\nExpand for details about: turns"
    count = iter(range(10_000))

    def pieces(view, chunk, known=False):
        monkeypatch.setattr(leaf_prep, "_LEAF_PREP", leaf_prep._LeafPrep())
        engine = _engine(tmp_path / str(next(count)), window=1_000_000, leaf_chunk_tokens=chunk, context_threshold=0.8,
                         fresh_tail_count=4, embeddings_enabled=False, large_output_externalization_enabled=True,
                         large_output_externalization_path=str(tmp_path / "payloads"))
        try:
            if known:  # Replay the suffix with the same fast model the preceding pieces already measured.
                engine._estimates_of_this_route().leaf_seconds_per_token[engine._primary_summary_route()] = [1 / chunk]
            _turn_end(engine, deepcopy(view), tokens_now=NOW)
            return leaf_prep.ready_chain(engine._store.db_path, "conv", 0)
        finally:
            engine.shutdown()

    seen = {"sooner or the same": 0, "as before": 0}
    for seed in range(first, first + 10):
        rng = random.Random(seed)
        view, chunk = _drawn(rng, monkeypatch), rng.choice([8_000, 20_000, 24_000])
        start, joined = 1, _joined_behind(view)
        known = False
        for leaf in pieces(view, chunk):
            last, size = leaf.covered_store_ids[-1] - 1, leaf.source_tokens
            this, following = view[last]["role"], view[last + 1]["role"]
            covered = view[start:last + 1]
            whole = {call["id"] for message in covered for call in message.get("tool_calls", ())} == {
                message["tool_call_id"] for message in covered if message["role"] == "tool"}
            assert whole and (following == "user" or this == "tool" != following), (seed, last)
            if 4_000 <= size <= chunk and last not in joined:
                seen["sooner or the same"] += 1
            else:
                with monkeypatch.context() as before:
                    before.setattr(leaf_prep, "count_tokens", lambda text: 0 if text.startswith("\n[preview") else REAL(text))
                    replay = pieces([view[0], *view[start:]], chunk, known)
                    assert replay[0].covered_end - 1 == last - start + 1, (seed, last, size)
                seen["as before"] += 1
            known |= leaf.level == 1 and size * 2 >= chunk
            start = last + 1
    assert seen["sooner or the same"] > 40


def test_an_equal_share():
    whole = {n: externalized_preview(_text(n)) for n in range(1, 11)} | {11: "\n[preview: short]", 12: None, 13: ""}
    size = tokens.count_tokens(whole[1])
    assert share_previews(whole, range(1, 14), 11 * size) is whole
    cut = share_previews(whole, range(1, 14), 5 * size)
    assert sum(REAL(text) for text in cut.values() if text) <= 5 * size and (cut[11], cut[12], cut[13]) == (whole[11], None, "")
    for n in range(1, 11):
        start, end = cut[n].split(" … ")
        assert whole[n].startswith(start) and whole[n].endswith(end) and len(start) > 1.8 * len(end) > 200
    assert share_previews(whole, [1, 2], 2 * size) is whole
    assert min(len(text) for n, text in share_previews(whole, range(1, 11), 10).items() if n < 11) >= 99
