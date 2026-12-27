"""#4011: one parallel batch can fill the window even after a successful summary."""
import json
import time
from copy import deepcopy

import pytest

from hermes_lcm import host_uid_emit, tokens
from hermes_lcm.engine import LCMEngine
from hermes_lcm.externalize import extract_externalized_ref
from tests.harness import ScriptedSummarizer, make_engine, pin_char_counter

OVERHEAD = 18_000  # the host's prompt and tools
QUESTION = "read these files"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    pin_char_counter(monkeypatch)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    for name in ("_schedule_embedding_maintenance", "_schedule_rollup_maintenance"):
        monkeypatch.setattr(LCMEngine, name, lambda *a, **k: None)
    # The reader's model uses up the time for a second leaf.
    clock, elapsed = time.monotonic, 0
    monkeypatch.setattr(time, "monotonic", lambda: clock() + elapsed)

    def summarize(*args, **kwargs):
        nonlocal elapsed
        elapsed += 37
        return "Earlier turns." + " harbour" * 1478 + "\nExpand for details about: the harbour"

    return ScriptedSummarizer("scripted", fn=summarize).install(monkeypatch)


def start(folder, window):
    return make_engine(folder, window=window, platform="telegram", conversation_id="conv")


def batch(engine, system, sizes):
    rows = [{"role": "system", "content": "You help."}] if system else []

    def add(role, text, **fields):
        n = len(rows)
        rows.append(dict(role=role, content=text, timestamp=1_790_000_000.0 + n * 3, message_uid=f"m{n}", **fields))

    for turn in range(12 if engine.context_length == 128_000 else 20):
        add("user", f"Q#{turn:05d} " + "leaf " * 200)
        add("assistant", f"A#{turn:05d} " + "tree " * 1400)
    engine.ingest(deepcopy(rows))
    add("user", QUESTION)
    calls = [{"id": f"call_0_{i}", "type": "function",
              "function": {"name": "read_file", "arguments": json.dumps({"path": f"P#{i:05d}"})}}
             for i in range(len(sizes))]
    add("assistant", "", tool_calls=calls)
    for i, size in enumerate(sizes):
        add("tool", f"B#{i:05d} " + ("data " * (size // 5 + 1))[:size] + f" E#{i:05d}",
            tool_call_id=calls[i]["id"], tool_name="read_file")
    return rows


def compact(engine, rows):
    before = tokens.count_messages_tokens(rows) + OVERHEAD
    engine.update_from_response({"prompt_tokens": before, "completion_tokens": 9, "total_tokens": before + 9})
    engine.should_compress(before)
    return engine.compress(deepcopy(rows), current_tokens=before)


def stored(engine):
    return engine._store.get_session_messages("S", limit=10_000)


def check_chat(engine, rows, out):
    assert out
    nodes = engine._dag.get_session_nodes("S")
    assert nodes
    text = "\n".join(row["content"] for row in out)
    assert all(node.summary in text for node in nodes), "missing summary"
    covered = {source for node in nodes for source in node.source_ids}
    missing = [row["content"][:7] for row in stored(engine)
               if row["role"] in ("user", "assistant") and row["store_id"] not in covered and row["content"] not in text]
    assert not missing, f"rows missing without summary: {missing}"
    group = next(i for i, row in enumerate(rows) if row.get("tool_calls"))
    assert rows[group - 2]["content"] in text and QUESTION in text
    assert [row["tool_calls"] for row in out if row.get("tool_calls")] == [rows[group]["tool_calls"]]
    results = [row for row in out if row["role"] == "tool"]
    assert [row["tool_call_id"] for row in results] == [call["id"] for call in rows[group]["tool_calls"]]
    assert results[-1]["content"] == rows[-1]["content"]
    assert len(out) < len(rows) or tokens.count_messages_tokens(out) + OVERHEAD < (
        tokens.count_messages_tokens(rows) + OVERHEAD) * .95
    assert engine._survival_measure(out) <= int(engine.context_length * .85) - OVERHEAD


@pytest.mark.parametrize("window,count", [(w, n) for w in (128_000, 200_000) for n in (31, 32, 36, 56)]
                         + [(200_000, n) for n in (47, 48, 50, 53, 54, 55)] + [(1_000_000, n) for n in (299, 300)])
@pytest.mark.parametrize("system", [False, True])
def test_one_batch_keeps_the_summary_and_unsummarized_turns(tmp_path, window, count, system, offline):
    engine = start(tmp_path, window)
    rows = batch(engine, system, [11_000] * count)
    out = compact(engine, rows)
    assert len(offline.calls) == 1
    check_chat(engine, rows, out)
    engine.shutdown()


def references(rows):
    return {row["tool_call_id"]: ref for row in rows
            if row["role"] == "tool" and (ref := extract_externalized_ref(row["content"]))}


def expand(engine, ref):
    content, offset = "", 0
    while True:
        reply = json.loads(engine.handle_tool_call("lcm_expand", {"externalized_ref": ref, "content_offset": offset}))
        content += reply["content"]
        if not reply.get("next_content_offset"):
            return content
        offset = reply["next_content_offset"]


@pytest.mark.parametrize("system", [False, True])
@pytest.mark.parametrize("recovery", [False, True])
def test_references_open_and_replay_once(tmp_path, offline, system, recovery):
    engine = start(tmp_path, 128_000)
    rows = batch(engine, system, [10_900] * 34 + [11_500, 11_900])
    if recovery:
        size = engine._survival_measure(rows) + OVERHEAD
        out = engine.compress(deepcopy(rows), current_tokens=size, bypass_cooldown=True)
        assert engine._survival_measure(out) <= engine._survival_fit_budget(rows, size, size, int(.95 * engine.threshold_tokens))
    else:
        out = compact(engine, rows)
    check_chat(engine, rows, out)
    assert len(offline.calls) == 1
    refs = references(out)
    assert refs and next(iter(reversed(refs))) == "call_0_34"
    expected = {row["tool_call_id"]: row["content"] for row in rows if row["role"] == "tool"}
    for row in out:
        if row["role"] == "tool" and row["tool_call_id"] not in refs:
            assert row["content"] == expected[row["tool_call_id"]]
    held = [(row["store_id"], row["content"]) for row in stored(engine)]
    assert len(held) == len(rows)
    for turn in range(2):
        for role in ("assistant", "user"):
            out.append(dict(role=role, content=f"{role} follow-up {turn}", timestamp=1_790_010_000 + len(out),
                            message_uid=f"next-{len(out)}"))
        engine.ingest(deepcopy(out))
        assert len(stored(engine)) == len(held) + 2 * (turn + 1)
    engine.shutdown()
    engine = start(tmp_path, 128_000)
    engine.ingest(deepcopy(out))
    after = [(row["store_id"], row["content"]) for row in stored(engine)]
    assert after[:len(held)] == held and len(after) == len(held) + 4
    for call_id, ref in refs.items():
        assert expand(engine, ref) == expected[call_id]
    engine.shutdown()


def test_old_uncovered_then_largest_then_newest_only_as_needed(tmp_path):
    engine = start(tmp_path, 128_000)
    rows = batch(engine, False, [20, 9_500, 8_500, 9_000, 10_000, 11_000])
    small, covered, old, smaller, large, latest = rows[-6:]
    question, opener = rows[-8:-6]
    calls = opener["tool_calls"]
    view = [dict(question, content="Earlier question"), dict(opener, tool_calls=calls[:3]), small, covered, old,
            dict(role="assistant", content="Earlier answer"), question, dict(opener, tool_calls=calls[3:]),
            smaller, large, latest]
    before = deepcopy(view)
    size = engine._survival_measure(view)

    def fit(need, source):
        return engine._fit_tool_references(source, {id(covered): 2}, {2}, rows, size - need)

    assert fit(20_000, view) is None  # not enough even with all four
    one = fit(1000, view)
    assert list(references(one)) == ["call_0_2"]
    two = fit(3000, one)
    assert list(references(two)) == ["call_0_2", "call_0_4"]
    assert two[4] is one[4]  # never wrap an existing reference
    three = fit(4800, view)
    assert list(references(three)) == ["call_0_2", "call_0_3", "call_0_4"]
    four = fit(7400, view)
    assert list(references(four)) == ["call_0_2", "call_0_3", "call_0_4", "call_0_5"]
    assert all(four[i] is view[i] for i in [0, 1, 2, 3, 5, 6, 7])
    assert view == before
    engine.shutdown()


@pytest.mark.parametrize("covered", [True, False])
def test_safe_cut_and_failed_write_keep_the_original_cut(tmp_path, monkeypatch, covered):
    engine = start(tmp_path, 200_000)
    rows = batch(engine, False, [11_000] * 48)
    with monkeypatch.context() as patch:
        patch.setattr(engine, "_survival_fit", lambda messages, result, *a, **k: result)
        view = compact(engine, rows)
    ids = engine._get_store_id_map_for_messages(view)
    if covered:
        monkeypatch.setattr(engine, "_store_complete_node_covered", set)
    writes = []

    def fail_write(row, **kwargs):
        if kwargs["write"]:
            writes.append(row)
            return None
        return writer(row, **kwargs)

    writer = engine._maybe_stub_active_tool_result
    monkeypatch.setattr(engine, "_maybe_stub_active_tool_result", fail_write)
    args = view, 1, 152_000, True, "compacted", ids, True
    main = engine._survival_cut(*args)
    assert main and main[1] > 0
    assert json.dumps(engine._survival_cut(*args, reference_input=rows)) == json.dumps(main)
    assert len(writes) == (0 if covered else 1)
    engine.shutdown()
