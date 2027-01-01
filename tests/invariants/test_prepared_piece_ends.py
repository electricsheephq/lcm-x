"""Prepared pieces across a host join, a delayed result and a size refusal (#3405)."""

import random
from collections import Counter
from functools import lru_cache
from itertools import count

import pytest

from hermes_lcm import leaf_prep, tokens
from hermes_lcm.compaction import select_oldest_leaf_chunk
from hermes_lcm.tokens import count_messages_tokens
from tests.test_787_slice1_background_leaf_prep import _engine, _frontier, _leaf_sources, _turn_end
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider
from tests.test_many_filed_results_in_a_piece import NOW, _group, _ids, _joined_behind, _long, _talk, _turns
from tests.test_prepared_pieces_joined_rows import _view


def _ready(engine):
    return leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))


def _stored(engine):
    return engine._store.get_session_messages("S", limit=100_000)


def _check_pass(engine, view, missing, *, current_tokens):
    """I1, I2, I4, I8, I9, I11. Only a summary shown in this chat can take a row out of it."""
    before, frontier = _stored(engine), _frontier(engine)
    out = engine.compress(view, current_tokens=current_tokens)
    assert out and _frontier(engine) > frontier
    assert _stored(engine) == before
    text = "\n".join(row.get("content") or "" for row in out)
    for role in ("user", "assistant"):
        last = next(row for row in reversed(view) if row["role"] == role)
        assert last["content"] in text
    nodes = engine._summary_frontier_nodes()
    assert nodes and all(f"node {node.node_id})]" in text and node.summary.splitlines()[0] in text for node in nodes)
    # The draw gives each message distinct text or a distinct set of call IDs.
    identities = {(row["role"], row["content"], row["tool_call_id"],
                   tuple(call["id"] for call in row["tool_calls"] or ())) for row in before}
    assert len(identities) == len(before)
    covered = [sid for source in _leaf_sources(engine) for sid in source]
    assert len(covered) == len(set(covered))
    shown = {row["message_uid"] for row in out if row.get("message_uid")}
    shown.update(uid for row in out for uid in row.get("_absorbed_message_uids", ()))
    calls = Counter(call["id"] for row in out for call in row.get("tool_calls", ()))
    results = Counter(row["tool_call_id"] for row in out if row["role"] == "tool")
    assert calls == results, (calls - results, results - calls)
    assert all(n == 1 for n in calls.values())
    for row in before:
        sid = row["store_id"]
        if row["role"] == "system" or sid in covered:
            continue
        if row["role"] == "tool":
            name = row["tool_call_id"]
            listed = results[name] == 1
        elif row["tool_calls"]:
            listed = all(calls[call["id"]] == 1 for call in row["tool_calls"])
        else:
            listed = f"m{sid}" in shown or row["content"].strip() in text
        if not listed:
            missing.append((frontier, _frontier(engine), sid, row["role"], row["tool_call_id"]))
    return out


@pytest.fixture
def prepare(tmp_path, monkeypatch, provider):
    engines = []

    def start(name, chunk=20_000, window=1_000_000, **settings):
        path = tmp_path
        _ids(path, monkeypatch, "shipped")
        monkeypatch.setattr(leaf_prep, "_LEAF_PREP", leaf_prep._LeafPrep())
        engine = _engine(path, window=window, leaf_chunk_tokens=chunk, fresh_tail_count=4, context_threshold=0.8,
                         embeddings_enabled=False, large_output_externalization_enabled=True, l3_truncate_tokens=512,
                         large_output_externalization_path=str(path / "payloads"), **settings)
        engines.append(engine)
        # Exercise the larger cut on a route with a measured pace. Cold and slow routes are checked separately.
        engine._estimates_of_this_route().leaf_seconds_per_token[engine._primary_summary_route()] = [1 / chunk]
        return engine
    yield start
    for engine in engines:
        engine.shutdown()


def _number(rows, start=1):
    # _long's example time is based on size. Here questions arrive in order, even a short one after a long one.
    return [{**row, "message_uid": f"m{n}", **({"timestamp": 1_790_000_000.0 + n} if row["role"] == "user" else {})}
            for n, row in enumerate(rows, start)]


def _ordered(rows):
    results = {row["tool_call_id"]: row for row in rows if row["role"] == "tool"}
    listed = []
    for row in rows:
        if row["role"] != "tool":
            listed.append(row)
            listed.extend(results[call["id"]] for call in row.get("tool_calls", ()))
    return _view(listed)


def _refused():
    return sum(value for key, value in leaf_prep._LEAF_PREP.counters.items() if key.startswith("rejected_"))


@pytest.mark.parametrize("system", [False, True])
@pytest.mark.parametrize("case", ["short", "joined", "late", "retry", "stamped retry"])
def test_two_jobs_prepare_a_piece_the_pass_uses(prepare, provider, case, system):
    prompts = []

    def reply(prompt):
        prompts.append(prompt)
        if "retry" in case and len(prompts) <= 2:
            raise RuntimeError("maximum context length exceeded")
        return f"Summary no. {len(prompts)}." + " word" * 1_923 + "\nExpand for details about: turns"

    provider.result = reply
    engine = prepare(case, summary_input_stamps=case == "stamped retry")
    head = [{"role": "system", "content": "system prompt"}] if system else []
    if case == "short":
        rows = [*_talk(600, "tiny"), *_talk(11_000, "large")]
    elif case == "joined":
        rows = [_long("user", 4_000, "one"), _long("user", 16_500, "two"), _long("assistant", 150, "both")]
    else:
        call, first, late = _group(2)
        rows = [_long("user", 5_500, "read"), call, first, _long("user", 1_200, "next"),
                _long("assistant", 6_000 if "retry" in case else 15_000, "reply"), late]
    prefix = _talk(3_000, "safe") if "retry" in case else []
    view = _number([*head, *prefix, *rows, *_turns(80)])
    _turn_end(engine, view, tokens_now=NOW)
    first_job = list(_ready(engine))
    view += _number(_turns(2, start=900), len(view) + 1)
    _turn_end(engine, view, tokens_now=NOW + 2_000)
    chain = _ready(engine)
    missing = []
    _check_pass(engine, _ordered(view), missing, current_tokens=engine.threshold_tokens + 10_000)
    assert not missing
    assert first_job and chain[:len(first_job)] == first_job
    assert chain[0].covered_store_ids[-1] == len(head) + len(prefix or rows)
    assert chain[0].source_tokens >= 4_000
    assert tuple(_leaf_sources(engine)[0]) == chain[0].covered_store_ids
    assert leaf_prep._LEAF_PREP.counters["promoted"] and not _refused()
    if prefix:
        assert "safe" in prompts[2] and "RESULT001" not in prompts[2] and "read alpha" not in prompts[2]
    else:
        assert "...[truncated]..." not in prompts[0]


def _check_ends(engine, chunk):
    """Compare from each actual start, even when a longer piece moved every start after it."""
    rows = _stored(engine)
    messages = [engine._store.to_openai_msg(row) for row in rows]
    joined = _joined_behind([{}, *rows])
    last_result = {row["tool_call_id"]: row["store_id"] for row in rows if row["role"] == "tool"}
    for leaf in _ready(engine):
        start, end = leaf.covered_store_ids[0] - 1, leaf.covered_end
        assert leaf.covered_store_ids == tuple(range(start + 1, end + 1))
        assert leaf_prep.host_unit_boundary(rows[end - 1], rows[end])
        open_call = any(last_result[call["id"]] > end for row in rows[start:end] for call in row["tool_calls"] or ())
        if end not in joined and not open_call and leaf.source_tokens >= 4_000:
            continue
        # The old fallback backs up to the nearest host unit, or takes the first unit whole.
        normal = select_oldest_leaf_chunk(messages[start:-4], chunk)
        old = leaf_prep.leaf_host_unit_end(start, start + len(normal), len(rows) - 4,
                                          lambda at: leaf_prep.host_unit_boundary(rows[at - 1], rows[at]))
        assert end == old, (start, end, old)


def _answer(question, size, name):
    # Hermes can join two answers into a single 64 KiB row. Quote the question and
    # number the observations so it doesn't look like a model stuck in a loop.
    row = _long("assistant", size, name)
    words = question["content"].split(" ", 5)[:5]
    line = " ".join(words)
    length = len(row["content"])
    row["content"] = (name + " " + "".join(f"{line} ({i}). " for i in range(length // len(line) + 1)))[:length]
    return row


def _draw(seed):
    rng = random.Random(seed)
    left = rng.randint(0, 40)
    for n in range(10):
        rows = []
        for part in range(rng.choice([1, 1, 2, 3])):
            size = int(10 * 1_600 ** rng.random())
            rows.append(_long("user", size, f"q{seed}-{n}-{part}"))
        if left and (n == 9 or rng.random() < 0.6):
            count = left if n == 9 else min(left, rng.choice([1, 2, 5, 20]))
            group = _group(count, first=100 * seed + left - count + 1)
            left -= count
            if rng.randrange(2):
                size = rng.randint(100, 8_000)
                question = _long("user", size, f"question intervening {seed}-{n}")
                group[-1:-1] = [question, _answer(question, size, f"answer intervening {seed}-{n}")]
            rows.extend(group)
        rows.append(_answer(rows[0], int(10 * 1_600 ** rng.random()), f"a{seed}-{n}"))
        yield rows
    for n in range(20):
        yield _turns(1, start=seed * 100 + n)


def _stream(chat):
    # Keep drawing behind the last turn, even when the two selectors leave different amounts of room.
    for block in count(chat * 5, 120 * 5):
        for seed in range(block, block + 5):
            yield from _draw(seed)


def _grow(engine, view, turns):
    # The host counts the joined list plus its system prompt and tools. A fixed total teaches
    # survival fit a fictitious overhead that it keeps for the rest of the chat.
    start = (len(_stored(engine)) or len(view)) + 1
    rows, listed = [], list(view)
    request = count_messages_tokens(view) + 40_000
    while request < engine.threshold_tokens:
        turn = _number(next(turns), start + len(rows))
        rows.extend(turn)
        shown = _ordered(turn)
        listed.extend(shown)
        request += count_messages_tokens(shown)
    assert request == count_messages_tokens(listed) + 40_000
    _turn_end(engine, [*view, *rows], tokens_now=request)
    assert len(_stored(engine)) == start + len(rows) - 1
    return listed, request


# Keep the eight chats that exposed the old assertions, plus a 20k chat for all three sizes.
# Five passes each on main 4a92bcd0bb93da98fdb32c5c0412fbb45fe24dae, same draw and host count.
# Summaries refused and calls while waiting, here: 110 and 136 together, on that main 410 and 434.
CHATS = {28: (10, 10), 31: (29, 58), 3: (24, 23), 14: (10, 12), 15: (15, 9), 24: (0, 0), 32: (13, 12), 39: (9, 12), 0: (0, 0)}


def test_late_call_never_publishes_an_empty_summary(prepare, provider, monkeypatch, shipped_defaults):
    _five_passes(prepare, provider, 32, monkeypatch)


@pytest.mark.parametrize("chat", CHATS)
def test_five_compactions_keep_every_row(prepare, provider, chat, monkeypatch):
    refused, waiting = _five_passes(prepare, provider, chat, monkeypatch)
    most_refused, most_waiting = CHATS[chat]
    assert refused <= most_refused and waiting <= most_waiting


def _five_passes(prepare, provider, chat, monkeypatch):
    monkeypatch.setattr(tokens, "count_tokens", lru_cache(maxsize=2048)(tokens.count_tokens))
    chunk = random.Random(chat).choice([8_000, 20_000, 24_000])
    engine = prepare(chat, chunk, summary_prefix_target_tokens=200_000)
    view = _number([{"role": "system", "content": "system prompt"}] if chat % 2 else [])
    turns = _stream(chat)
    refused = 0
    for step in range(1, 6):
        listed, current = _grow(engine, view, turns)
        _check_ends(engine, chunk)
        before = _refused()
        missing = []
        view = _check_pass(engine, listed, missing, current_tokens=current)
        refused += _refused() - before
        if missing:
            # #2934: only this late result in a group larger than the piece, for one pass.
            assert (chat, step) == (14, 2) and [row[2:] for row in missing] == [(176, "tool", "c7204")]
            call = next(row for row in listed if any(c["id"] == "c7204" for c in row.get("tool_calls", ())))
            ids = {c["id"] for c in call["tool_calls"]}
            group = [call, *(row for row in listed if row.get("tool_call_id") in ids)]
            assert count_messages_tokens(group) > chunk
        if (chat, step) == (14, 3):
            assert any(176 in source for source in _leaf_sources(engine))
        engine.note_turn_complete()

    return refused, provider.on("MainThread")


@pytest.mark.parametrize(("chunk", "window", "size"), [
    (8_000, 1_000_000, 28_000),  # ten thirds of the normal budget
    (32_000, 1_000_000, 82_000),  # absolute limit
    (20_000, 55_000, 23_000),  # two fifths of the window
])
def test_beyond_the_limit_the_old_cut_still_starts_the_next_piece(prepare, chunk, window, size):
    engine = prepare(chunk, chunk, window)
    rows = [_long("user", 5_000, "one"), _long("user", size - 5_000, "two"), _long("assistant", 150, "both")]
    _turn_end(engine, _number([*rows, *_turns(80)]), tokens_now=window * 79 // 100)
    first, following, *_ = _ready(engine)
    assert first.covered_store_ids == (1,) and following.covered_store_ids[0] == 2


def test_a_good_end_under_half_a_chunk_beats_a_later_split(prepare):
    engine = prepare("early")
    rows = [*_talk(3_000, "safe"), _long("user", 4_000, "one"), _long("user", 16_500, "two"),
            _long("assistant", 150, "both")]
    _turn_end(engine, _number([*rows, *_turns(40)]), tokens_now=NOW)
    first, following, *_ = _ready(engine)
    assert first.covered_store_ids == (1, 2) and following.covered_store_ids == (3, 4, 5)


@pytest.mark.parametrize("failure", [
    "size", "plain size", "timeout", "empty", "slow", "unknown", "file", "unusable", "quota",
])
def test_a_failed_or_too_slow_extension_goes_back_to_the_original_end(prepare, provider, monkeypatch, failure):
    from hermes_lcm import engine as summary

    size_refusal = failure in ("size", "plain size")
    settings = {"summary_prompt_version": 1} if failure == "plain size" else {}
    engine = prepare(failure, 24_000, summary_timeout_ms=120_000, **settings)
    samples = engine._estimates_of_this_route().leaf_seconds_per_token[engine._primary_summary_route()]
    if failure == "unknown":
        samples.clear()
    if failure == "slow":
        samples.append(50 / 24_000)
    call, early, late = _group(2)
    rows = [_long("user", 11_900, "start"), call, early]
    for i, size in enumerate([1_800] * 3 + [4_920] * 5):
        rows.extend(_talk(size, f"pair-{i}"))
    view = _number([*rows, late, *_turns(8)])
    prompts = []
    read = summary.load_externalized_payload

    def load(ref, **kwargs):
        payload = read(ref, **kwargs)
        if payload and payload.get("tool_call_id") == "c2":
            raise OSError("unreadable result")
        return payload

    if failure == "file":
        monkeypatch.setattr(summary, "load_externalized_payload", load)
    serialize = summary._serialize_leaf_input

    def unusable(batch, **kwargs):
        if any("pair-7" in str(row.get("content")) for row in batch):
            raise summary.LeafPrepUnavailable("a result of the longer piece is not on disk")
        return serialize(batch, **kwargs)

    if failure == "unusable":
        monkeypatch.setattr(summary, "_serialize_leaf_input", unusable)

    def answer(prompt):
        prompts.append(prompt)
        if failure == "quota":
            raise RuntimeError("Error code: 429 - insufficient_quota: You exceeded your current quota")
        if size_refusal and len(prompts) <= 2:
            raise RuntimeError("maximum context length exceeded")
        if "start alpha" in prompt and "pair-7" in prompt:
            if failure == "timeout" or failure == "slow" and tokens.count_tokens(prompt) * 50 / 24_000 > 120:
                raise TimeoutError("summary timed out")
            if failure == "empty":
                return ""
        return "Summary of the chat.\nExpand for details about: turns"

    provider.result = answer
    _turn_end(engine, view, tokens_now=NOW)
    if failure == "quota":
        assert len(prompts) == 1 and "pair-7" in prompts[0] and not _ready(engine)  # it waits, as main does
        return
    if size_refusal:
        # A refused dated piece goes again without labels, all of it, before it gets shorter.
        assert ("Now:" in prompts[0]) == (failure == "size")
        assert ("pair-7" in prompts[1]) == (failure == "size")
        assert "Now:" not in prompts[1] and "Now:" not in prompts[2]
        assert "...[truncated]..." not in prompts[2]
    assert _ready(engine) and not engine._summary_circuit_breaker._open_until
    first = _ready(engine)[0]
    assert first.covered_store_ids == tuple(range(1, 10))
    extended = size_refusal or failure in ("timeout", "empty")
    assert ("pair-7" in prompts[0]) == extended
    original = prompts[int(extended) + (failure == "size")]
    assert "pair-2" in original and "pair-3" not in original
    assert "RESULT001BEGINS" in original
    accepted = prompts[int(extended) + size_refusal]
    assert "start alpha" in accepted and first.level == (2 if failure == "plain size" else 1)
    for i in range(8):
        for role in ("question", "answer"):
            assert (f"{role} pair-{i}" in accepted) == (i < 3)


def test_preparation_learns_the_route_pace_before_any_foreground_call(tmp_path, monkeypatch, provider):
    import time

    engine = _engine(tmp_path, window=1_000_000, leaf_chunk_tokens=24_000)
    elapsed = 0.0
    monkeypatch.setattr(time, "monotonic", lambda: 10_000.0 + elapsed)

    def answer(prompt):
        nonlocal elapsed
        elapsed += tokens.count_tokens(prompt) * 30 / 24_000
        return "Earlier turns.\nExpand for details about: turns"

    provider.result = answer
    try:
        estimates = engine._estimates_of_this_route()
        route = engine._primary_summary_route()
        assert not estimates.leaf_seconds_per_token
        _turn_end(engine, _number(_turns(200)), tokens_now=NOW)
        calls = provider.on("lcm-leaf-prep")
        assert calls and not provider.on("MainThread")
        assert estimates.leaf_seconds_per_token.get(route) == pytest.approx([30 / 24_000] * min(calls, 8))
        assert not estimates.calls and not estimates.finalize
    finally:
        engine.shutdown()


@pytest.mark.parametrize("system", [False, True])
def test_two_delayed_results_do_not_split_the_joined_answer(prepare, provider, system):
    engine = prepare("two results")
    head = [{"role": "system", "content": "system prompt"}] if system else []
    call, first, late, last = _group(3)
    rows = [_long("user", 5500, "read"), call, first, _long("user", 1200, "next"),
            _long("assistant", 15000, "reply"), late, last, _long("assistant", 150, "also")]
    view = _number([*head, *rows, *_turns(80)])
    _turn_end(engine, view, tokens_now=NOW)
    piece = _ready(engine)[0]
    missing = []
    _check_pass(engine, _ordered(view), missing, current_tokens=engine.threshold_tokens + 10_000)
    assert piece.covered_end == len(head) + len(rows)
    assert not missing and not _refused()
