"""#2519: lcm_expand shows which tool calls stand in a message that it opens."""

import base64
import json
import time

import pytest

from hermes_lcm import cloud_reader
from hermes_lcm.dag import SummaryNode
from hermes_lcm.tokens import count_tokens

from .engine_helpers import engine as engine
from .harness import pin_char_counter

PAYLOAD = base64.b64encode(b"LCM payload boundary repro " * 900).decode()
COMMAND = json.dumps({"command": "restorecon -Rv /srv/teapot"})


@pytest.fixture(autouse=True)
def char_counter(monkeypatch):
    pin_char_counter(monkeypatch)


def call(arguments, name="terminal"):
    return {"id": "c1", "type": "function", "function": {"name": name, "arguments": arguments}}


def store(engine, *calls, content="", session="test-session", raw=None):
    store_id = engine._store.append(session, {"role": "assistant", "content": content, "tool_calls": list(calls)})
    if raw is not None:
        engine._store._conn.execute("UPDATE messages SET tool_calls = ? WHERE store_id = ?", (raw, store_id))
        engine._store._conn.commit()
    return store_id


def summary(engine, store_ids, session="test-session"):
    return engine._dag.add_node(SummaryNode(
        session_id=session, depth=0, summary="s", token_count=1, source_token_count=1,
        source_ids=store_ids, source_type="messages", created_at=time.time()))


def expand(engine, **args):
    return json.loads(engine.handle_tool_call("lcm_expand", args))


def follow(engine, hint):
    """What the call in a hint returns: one message."""
    def lcm_load_session(**args):
        return json.loads(engine.handle_tool_call("lcm_load_session", args))
    page = eval(hint, {"lcm_load_session": lcm_load_session})
    assert len(page["messages"]) == 1
    return page["messages"][0]


def tokens(calls):
    return sum(count_tokens(c["name"]) + count_tokens(c["arguments"]) for c in calls)


def test_command_of_an_empty_message_is_shown_in_both_ways_of_opening(engine):
    store_id = store(engine, call(COMMAND))
    shown = [{"name": "terminal", "arguments": COMMAND, "arguments_chars": len(COMMAND)}]
    message = expand(engine, store_id=store_id)
    assert (message["content"], message["tool_calls"]) == ("", shown)
    listed = expand(engine, node_id=summary(engine, [store_id]))["expanded"]
    assert [(m["content"], m["tool_calls"]) for m in listed] == [("", shown)]
    assert "session_hint" not in message and "session_hint" not in listed[0]


def test_long_call_gets_what_the_text_leaves_and_says_how_to_read_it_whole(engine):
    arguments = json.dumps({"content": "abcdefgh " * 1_665}).ljust(15_000)
    text = "I write the file. " * 40
    store_id = store(engine, call(arguments, "write_file"), content=text)

    message = expand(engine, store_id=store_id, max_tokens=1_000)
    shown, = message["tool_calls"]
    assert message["content"] == text
    assert (shown["name"], shown["arguments_chars"], shown["arguments_truncated"]) == ("write_file", 15_000, True)
    assert arguments.startswith(shown["arguments"])
    assert 990 <= count_tokens(text) + tokens([shown]) <= 1_000
    assert follow(engine, message["session_hint"])["tool_calls"][0]["function"]["arguments"] == arguments

    whole = expand(engine, store_id=store_id, max_tokens=5_000)
    assert whole["tool_calls"] == [{"name": "write_file", "arguments": arguments, "arguments_chars": 15_000}]
    assert "session_hint" not in whole


def test_text_keeps_its_length_and_a_call_gets_200_characters_without_room(engine):
    text, arguments = "word " * 2_000, "x" * 900
    plain = engine._store.append("test-session", {"role": "assistant", "content": text})
    with_call = store(engine, call(arguments), content=text)
    before, after = (expand(engine, store_id=i, max_tokens=300) for i in (plain, with_call))
    text_fields = [key for key in before if key.startswith("content") or key in ("next_content_offset", "has_more")]
    assert before["has_more"] and [before[k] for k in text_fields] == [after[k] for k in text_fields]
    assert [(c["arguments"], c["arguments_truncated"]) for c in after["tool_calls"]] == [("x" * 200, True)]


def test_twenty_calls_share_the_room_in_their_order(engine):
    arguments = [f"{n:02d} " + "y" * 2_000 for n in range(20)]
    store_id = store(engine, *(call(a, f"tool_{n}") for n, a in enumerate(arguments)))
    for max_tokens, first in ((3_000, 2_003), (100, 200)):
        shown = expand(engine, store_id=store_id, max_tokens=max_tokens)["tool_calls"]
        assert [c["name"] for c in shown] == [f"tool_{n}" for n in range(20)]
        assert all(a.startswith(c["arguments"]) and len(c["arguments"]) >= 200 for a, c in zip(arguments, shown))
        sizes = [len(c["arguments"]) for c in shown]
        assert sizes[0] == first and sizes == sorted(sizes, reverse=True) and sizes[-1] == 200
        assert [c.get("arguments_truncated", False) for c in shown] == [size < 2_003 for size in sizes]
    assert tokens(expand(engine, store_id=store_id, max_tokens=3_000)["tool_calls"]) <= 3_000


def test_summary_cuts_each_call_at_400_characters(engine):
    arguments = "z" * 401
    store_id = store(engine, call("k" * 400), call(arguments))
    message, = expand(engine, node_id=summary(engine, [store_id]), max_tokens=50_000)["expanded"]
    assert message["tool_calls"] == [
        {"name": "terminal", "arguments": "k" * 400, "arguments_chars": 400},
        {"name": "terminal", "arguments": "z" * 400, "arguments_chars": 401, "arguments_truncated": True}]
    assert follow(engine, message["session_hint"])["tool_calls"][1]["function"]["arguments"] == arguments


@pytest.mark.parametrize("opening, boundary", [("store_id", 200), ("node_id", 400)])
@pytest.mark.parametrize("inline", [False, True])
def test_long_tool_name_keeps_the_whole_mark_and_charges_only_its_preview(engine, opening, boundary, inline):
    head = "- " * (boundary // 2 - 5)
    mark = f"[inline data, {len(PAYLOAD)} characters]" if inline else "[Externalized LCM ingest payload: ref=example]"
    name = head + (PAYLOAD if inline else mark) + " " + "- " * 1_200
    arguments = "x" * 2_000 if opening == "store_id" else "x"
    first = store(engine, raw=json.dumps([call(arguments, name)]))
    second = store(engine, content="The next message.")
    target = first if opening == "store_id" else summary(engine, [first, second])
    answer = expand(engine, **{opening: target}, max_tokens=300)
    message = answer if opening == "store_id" else answer["expanded"][0]
    shown, = message["tool_calls"]
    assert shown["name"] == head + mark and shown["name_truncated"] is True
    assert "session_hint" in message
    if opening == "store_id":
        assert 295 <= tokens([shown]) <= 300
    else:
        assert shown["arguments"] == "x" and "arguments_truncated" not in shown
        assert [row["store_id"] for row in answer["expanded"]] == [first, second]


def test_summary_of_forty_messages_pages_to_the_end_with_every_message_once(engine):
    texts = [f"step {n}: " + "now I look at the next part " * 3 for n in range(40)]
    ids = [store(engine, call(json.dumps({"command": f"make part-{n} " + "v" * (n * 20)})), content=text)
           for n, text in enumerate(texts)]
    node_id = summary(engine, ids)
    seen, offset, pages = [], 0, 0
    while offset is not None:
        page = expand(engine, node_id=node_id, max_tokens=1_000, source_offset=offset)
        pages += 1
        seen += page["expanded"]
        used = sum(count_tokens(m["content"]) + tokens(m["tool_calls"]) for m in page["expanded"])
        assert used <= 1_000 + 102  # at most the calls of the last message stand past the room
        position = page["pagination"]
        assert position["next_content_offset"] == 0
        assert position["has_more"] == (position["next_source_offset"] is not None) == (len(seen) < 40)
        assert position["returned_sources"] == len(page["expanded"])
        offset = position["next_source_offset"]
    assert [(m["store_id"], m["content"]) for m in seen] == list(zip(ids, texts))
    assert [m["tool_calls"][0]["arguments"].split()[2].rstrip('"}')[:7] for m in seen] == [
        f"part-{n}" for n in range(40)]
    assert 4 <= pages <= 8  # the texts alone fill two pages


def test_small_calls_before_long_outputs_need_no_more_pages(engine):
    def read(with_calls):
        texts, ids = [], []
        for n in range(8):
            output = (f"output {n}: " + "the next line. " * 600)[:8_396]
            assert count_tokens(output) == 2_100
            texts += ["", output]
            ids += [store(engine, *([call(json.dumps({"command": f"make {n}"}))] if with_calls else [])),
                    engine._store.append("test-session", {"role": "tool", "content": output, "tool_call_id": "c1"})]
        node_id, pages, pieces = summary(engine, ids), 0, []
        position = {"next_source_offset": 0, "next_content_offset": 0, "has_more": True}
        while position["has_more"]:
            page = expand(engine, node_id=node_id, source_offset=position["next_source_offset"],
                          content_offset=position["next_content_offset"])
            pages, position = pages + 1, page["pagination"]
            pieces += [(m["source_index"], m["content_offset"], m["content"]) for m in page["expanded"]]
        assert pieces == sorted(pieces) and len({piece[:2] for piece in pieces}) == len(pieces)
        assert ["".join(p[2] for p in pieces if p[0] == index) for index in range(16)] == texts
        return pages

    assert read(with_calls=True) == read(with_calls=False) == 5


def test_text_longer_than_a_page_is_still_paged_whole(engine):
    texts = ["short", "long text " * 700, "end"]
    node_id = summary(engine, [store(engine, call(COMMAND), content=text) for text in texts])
    read, position = {}, {"next_source_offset": 0, "next_content_offset": 0, "has_more": True}
    while position["has_more"]:
        page = expand(engine, node_id=node_id, max_tokens=500, source_offset=position["next_source_offset"],
                      content_offset=position["next_content_offset"])
        for message in page["expanded"]:
            read[message["source_index"]] = read.get(message["source_index"], "") + message["content"]
            assert message["tool_calls"][0]["arguments"] == COMMAND
        position = page["pagination"]
    assert read == dict(enumerate(texts))


@pytest.mark.parametrize("raw,shown", [
    ("not json", [("", "not json")]),
    ('"only text"', [("", "only text")]),
    ("7", [("", "7")]),
    ('{"function": {"name": "terminal", "arguments": "ls"}}', [("terminal", "ls")]),
    ('{"other": 1}', [("", '{"other": 1}')]),
    ('[null, 5, "ls", ["a"]]', [("", "null"), ("", "5"), ("", "ls"), ("", '["a"]')]),
    ('[{"function": "terminal"}]', [("", '{"function": "terminal"}')]),
    ('[{"function": null, "name": "flat", "arguments": "ls"}]', [("flat", "ls")]),
    ('[{"function": {"name": "terminal"}}]', [("terminal", '{"function": {"name": "terminal"}}')]),
    ('[{"function": {"name": null, "arguments": null}}]', [("", "null")]),
    ('[{"function": {"name": ["n"], "arguments": {"command": "ls é"}}}]', [('["n"]', '{"command": "ls é"}')]),
])
def test_unexpected_forms_are_shown_as_text(engine, raw, shown):
    store_id = store(engine, call("x"), raw=raw)
    expected = [{"name": name, "arguments": text, "arguments_chars": len(text)} for name, text in shown]
    assert expand(engine, store_id=store_id)["tool_calls"] == expected
    assert expand(engine, node_id=summary(engine, [store_id]))["expanded"][0]["tool_calls"] == expected


def test_message_of_another_session_follows_the_rule_for_its_text(engine):
    store_id = store(engine, call("a" * 500), content="moved it", session="other's")
    node_id = summary(engine, [store_id], session="other's")
    message = expand(engine, store_id=store_id, max_tokens=60)
    assert (message["content"], message["from_current_session"]) == ("moved it", False)
    assert message["tool_calls"][0]["arguments"] == "a" * len(message["tool_calls"][0]["arguments"])
    assert follow(engine, message["session_hint"])["tool_calls"][0]["function"]["arguments"] == "a" * 500
    hidden = engine.handle_tool_call("lcm_expand", {"node_id": node_id})
    assert "not found in current session" in hidden and "aaaa" not in hidden and "moved it" not in hidden
    named = expand(engine, node_id=node_id, session_id="other's")["expanded"][0]
    assert (named["content"], named["tool_calls"][0]["arguments"]) == ("moved it", "a" * 400)


def test_message_without_calls_is_the_same_byte_for_byte(engine):
    empty = store(engine, content="no call here", raw="[]")
    engine._store._conn.execute("UPDATE messages SET timestamp = 100")
    engine._store._conn.commit()
    answers = [engine.handle_tool_call("lcm_expand", args)
               for args in ({"store_id": empty}, {"node_id": summary(engine, [empty])})]
    assert answers[0] == json.dumps({
        "store_id": empty, "source_type": "raw_message", "session_id": "test-session", "source": "unknown",
        "conversation_id": "", "role": "assistant", "timestamp": 100.0, "tool_call_id": "",
        "from_current_session": True, "content": "no call here", "content_chars": 12, "content_offset": 0,
        "content_returned_chars": 12, "content_truncated": False, "next_content_offset": 0, "has_more": False})
    assert json.dumps(json.loads(answers[1])["expanded"]) == json.dumps([{
        "store_id": empty, "source_index": 0, "session_id": "test-session", "source": "unknown",
        "from_current_session": True, "role": "assistant", "content": "no call here", "content_chars": 12,
        "content_offset": 0, "content_returned_chars": 12, "content_truncated": False, "next_content_offset": 0,
        "content_source": "message"}])


def test_expand_query_does_not_show_calls(engine):
    node_id = summary(engine, [store(engine, call(COMMAND), content="moved it")])
    answer = engine.handle_tool_call("lcm_expand_query", {
        "node_ids": [node_id], "prompt": "which command", "output": "evidence"})
    assert "moved it" in answer and "restorecon" not in answer and '"tool_calls"' not in answer


def test_moved_arguments_keep_their_placeholder_with_its_reference(engine, tmp_path):
    engine._store._hermes_home = engine._hermes_home = str(tmp_path / "home")
    picture = "data:image/png;base64," + base64.b64encode(bytes(range(256)) * 80).decode()
    store_id = store(engine, call(json.dumps({"path": "/srv/teapot.png", "data": picture}), "write_file"))
    message = expand(engine, store_id=store_id)
    ref, = message["externalized_refs"]
    listed = expand(engine, node_id=summary(engine, [store_id]))["expanded"][0]
    for shown in (message["tool_calls"][0], listed["tool_calls"][0]):
        assert f"ref={ref}]" in shown["arguments"] and "arguments_truncated" not in shown
        assert "/srv/teapot.png" in shown["arguments"]


@pytest.mark.parametrize("payload", [
    "data:image/png;base64," + PAYLOAD, PAYLOAD, "\n".join(PAYLOAD[i:i + 76] for i in range(0, len(PAYLOAD), 76))])
def test_inline_data_in_an_old_row_is_a_mark_and_the_rest_stays(engine, payload):
    arguments = f"path=/srv/teapot.png\n{payload}\nmode: 0644"
    store_id = store(engine, call("x"), raw=json.dumps([call(arguments, "write_file")]))
    message = expand(engine, store_id=store_id, max_tokens=50_000)
    listed = expand(engine, node_id=summary(engine, [store_id]), max_tokens=50_000)["expanded"][0]
    for shown in (message["tool_calls"], listed["tool_calls"]):
        assert shown == [{"name": "write_file", "arguments_chars": len(arguments),
                          "arguments": f"path=/srv/teapot.png\n[inline data, {len(payload)} characters]\nmode: 0644"}]
    assert engine._store.get(store_id)["tool_calls"] == [call(arguments, "write_file")]


def test_cut_never_splits_the_mark_of_inline_data(engine):
    mark = f"[inline data, {len(PAYLOAD)} characters]"
    for before in (190, 390):
        arguments = "- " * (before // 2) + PAYLOAD + " " + "- " * 400
        store_id = store(engine, call("x"), raw=json.dumps([call(arguments)]))
        message = expand(engine, store_id=store_id, max_tokens=1 if before == 190 else 107)
        listed = expand(engine, node_id=summary(engine, [store_id]))["expanded"][0]
        assert message["tool_calls"][0]["arguments"] == "- " * (before // 2) + mark
        assert listed["tool_calls"][0]["arguments"].count(mark) == 1
        assert message["tool_calls"][0]["arguments_truncated"] and listed["tool_calls"][0]["arguments_truncated"]
    assert listed["tool_calls"][0]["arguments"] == "- " * 195 + mark


def test_inline_data_in_a_name_is_a_mark_too(engine):
    store_id = store(engine, call("x"), raw=json.dumps([call("ls", "data:image/png;base64," + PAYLOAD)]))
    shown, = expand(engine, store_id=store_id)["tool_calls"]
    assert (shown["name"], shown["arguments"]) == (f"[inline data, {len(PAYLOAD) + 22} characters]", "ls")


def test_cut_never_splits_the_reference_of_moved_arguments(engine, tmp_path):
    engine._store._hermes_home = engine._hermes_home = str(tmp_path / "home")
    arguments = json.dumps({"note": "why " * 60, "data": "data:image/png;base64," + PAYLOAD, "mode": "0644"})
    store_id = store(engine, call(arguments, "write_file"))
    message = expand(engine, store_id=store_id, max_tokens=1)
    ref, = message["externalized_refs"]
    listed = expand(engine, node_id=summary(engine, [store_id]))["expanded"][0]
    assert len(message["tool_calls"][0]["arguments"]) == 200
    assert listed["tool_calls"][0]["arguments"].endswith(f"; ref={ref}]")
    assert listed["tool_calls"][0]["arguments_truncated"]


def test_reader_of_several_stores_names_the_store_in_the_hint(engine):
    copy_id = "a" * 32
    store_id = store(engine, call("b" * 900))
    message = expand(engine, node_id=summary(engine, [store_id]))["expanded"][0]
    rebuilt = cloud_reader.rebuild(message, copy_id)
    assert rebuilt["tool_calls"] == message["tool_calls"]
    assert rebuilt["session_hint"] == (f'lcm_load_session(session_id="{copy_id}:test-session", '
                                       f'after_store_id="{copy_id}:{store_id - 1}", limit=1)')


def test_escaped_slashes_in_json_leave_the_path_but_not_the_picture(engine):
    payload = r"ABCDEFG\/" * 600
    arguments = r'{"path":"a\/b", "picture":"' + payload + '"}'
    store_id = store(engine, call("x"), raw=json.dumps([call(arguments, "write_file")]))
    for target in (dict(store_id=store_id), dict(node_id=summary(engine, [store_id]))):
        result = expand(engine, **target, max_tokens=50_000)
        shown = result.get("expanded", [result])[0]["tool_calls"][0]
        assert shown["arguments"] == arguments.replace(payload, "[inline data, 4800 characters]")
        assert shown["arguments_chars"] == len(arguments)
