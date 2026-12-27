"""I1: recognize a bound screenshot replay in Hermes' saved text form."""

import json
from copy import deepcopy

import pytest

from hermes_lcm.externalize import extract_externalized_ref, load_externalized_payload
from hermes_lcm.tokens import count_messages_tokens
from tests.invariants.host_uid_fixtures import non_uid_host  # noqa: F401
from tests.invariants.test_issue_2781_placeholder_walk import PRUNED, _bindings, _group, _msg, _open
from tests.test_issue_581_582_store_complete_survival import _rows, summaries as summaries

IMAGE = "data:image/png;base64," + "iVBORw0KGgoAAAANSUhEUgAA" * 400
CAPTION = "The login page shows two buttons"
PARTS = [{"type": "text", "text": CAPTION}, {"type": "image_url", "image_url": {"url": IMAGE}}]
SAVED = f"{CAPTION}\n[screenshot]"
CHANGED = "The login page shows three buttons\n[screenshot]"


def configure(engine, path):
    engine._config.large_output_externalization_enabled = True
    engine._config.large_output_externalization_threshold_chars = 200
    engine._config.large_output_externalization_path = str(path / "externalized")


def talk(tag, count):
    return [_msg(f"{tag}-{i}", "user" if i % 2 == 0 else "assistant") for i in range(count)]


def ingest_new_rows(engine, view):
    before = {row["store_id"] for row in _rows(engine)}
    engine.ingest(deepcopy(view))
    after = _rows(engine)
    assert before <= {row["store_id"] for row in after}
    return [row for row in after if row["store_id"] not in before]


@pytest.mark.parametrize("temperature", ["cold", "warm"])
@pytest.mark.parametrize(
    ("text", "expect_version"),
    [
        pytest.param(SAVED, False, id="screenshot"),
        pytest.param(PRUNED, False, id="cleared"),
        pytest.param(CHANGED, True, id="new-caption"),
        pytest.param("A completely different tool output", True, id="other-text"),
    ],
)
def test_saved_form_round_trip(tmp_path, monkeypatch, temperature, text, expect_version):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    path = tmp_path / "store"
    head, tail = talk("prefix", 20), talk("suffix", 12)
    call, tool = _group("target", 1, payload=PARTS)
    view = [*head, call, dict(tool, content=text), *tail, _msg("new", "user")]

    def replay(engine):
        fresh = ingest_new_rows(engine, view)
        assert [row["role"] for row in fresh if row["role"] == "user"] == ["user"]
        screenshot = _bindings(engine, [tool])[tool["message_uid"]]
        if not expect_version:
            assert [row["role"] for row in fresh] == ["user"]
            assert [kind for _, kind in screenshot] == ["canonical"]
        elif temperature == "cold":
            assert [row["content"] for row in fresh if row["role"] == "tool"] == [text]
            assert [kind for _, kind in screenshot] == ["canonical", "version"]

    with _open(path) as engine:
        configure(engine, path)
        assert len(ingest_new_rows(engine, [*head, call, tool, *tail])) == len(head) + 2 + len(tail)
        if temperature == "warm":
            replay(engine)
    with _open(path, restart=True) as engine:
        configure(engine, path)
        if temperature == "cold":
            replay(engine)
        else:
            fresh = ingest_new_rows(engine, view)
            # The warm cursor leaves older unstamped edits to the next cold ingest.
            assert [row["role"] for row in fresh] == (["assistant", "tool"] if expect_version else [])
            if expect_version:
                assert fresh[-1]["content"] == text
    for _ in range(2):
        with _open(path, restart=True) as engine:
            configure(engine, path)
            assert ingest_new_rows(engine, view) == []


@pytest.mark.parametrize(
    ("content", "saved"),
    [
        pytest.param([dict(PARTS[0]), dict(PARTS[1], detail="high")],
                     f"{CAPTION}\n[screenshot detail=high]", id="part-detail"),
        pytest.param([dict(PARTS[0]), {"type": "image_url", "image_url": {"url": IMAGE, "detail": "low"}}],
                     f"{CAPTION}\n[screenshot detail=low]", id="nested-detail"),
        pytest.param({"_multimodal": True, "content": [PARTS[1]]}, "[multimodal tool result]", id="envelope-no-text"),
        pytest.param({"_multimodal": True, "text_summary": 21, "content": PARTS}, "21", id="envelope-summary"),
        pytest.param([{"type": "text", "text": 42}, PARTS[1]], "42\n[screenshot]", id="numeric-text"),
    ],
)
def test_hermes_saved_form(tmp_path, monkeypatch, content, saved):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    path = tmp_path / "store"
    with _open(path) as engine:
        result = _group("target", 1, payload=content)[1]
        stored = dict(result, session_id=engine._session_id, store_id=1,
                      content=json.dumps(content, sort_keys=True))
        match = engine._host_uid_bytes_match
        assert match([1], dict(result, content=saved), {1: stored}) == 1
        if " detail=" in saved:
            legacy = saved[:saved.rindex(" detail=")] + "]"
            assert match([1], dict(result, content=legacy), {1: stored}) == 1
            forged = saved[:saved.rindex(" detail=")] + " detail=anything]"
            assert match([1], dict(result, content=forged), {1: stored}) is None


@pytest.mark.parametrize(
    "case",
    ["new-turn-reuses-call-id", "three-results", "text-then-cleared", "missing-file",
     "preexisting-version", "two-screenshots-same-caption"],
)
def test_saved_form_hard_cases(tmp_path, monkeypatch, case):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    path = tmp_path / "store"
    head, tail = talk("prefix", 6), talk("suffix", 4)
    call, tool = _group("target", 1, payload=PARTS)
    group = [call, tool]
    if case == "three-results":
        group = _group("target", 3, payload=PARTS)
        group[1]["content"] = "first result"
        group[3]["content"] = "third result"
        tool = group[2]
    if case == "two-screenshots-same-caption":
        group.extend(_group("second", 1, payload=PARTS))

    new = _msg("new", "user")
    initial = [*head, *group, *tail]
    view = [*head, *(dict(row, content=SAVED) if row["content"] == PARTS else row for row in group), *tail, new]
    if case == "new-turn-reuses-call-id":
        view.extend([dict(call, message_uid="new-call"), dict(tool, message_uid="new-result", content=SAVED)])

    with _open(path) as engine:
        configure(engine, path)
        assert len(ingest_new_rows(engine, initial)) == len(initial)
        if case == "preexisting-version":
            sid = engine._store.append("S", dict(tool, content=SAVED), conversation_id="conv")
            lineage, _ = engine._host_uid_lineage_key()
            engine._store.add_host_uid_bindings(lineage, [(sid, tool["message_uid"], "version", "version_new")])

    if case == "missing-file":
        for payload in (path / "externalized").glob("*.json"):
            payload.unlink()
    with _open(path, restart=True) as engine:
        configure(engine, path)
        fresh = ingest_new_rows(engine, view)
        if case == "new-turn-reuses-call-id":
            assert [row["role"] for row in fresh] == ["user", "assistant", "tool"]
            assert fresh[-1]["content"] == SAVED
            bindings = _bindings(engine, view[-2:])
            for message, row in zip(view[-2:], fresh[-2:]):
                assert bindings[message["message_uid"]] == [(row["store_id"], "canonical")]
        elif case == "missing-file":
            assert [row["content"] for row in fresh if row["role"] == "tool"] == [SAVED]
        else:
            assert [row["role"] for row in fresh] == ["user"]
        if case == "preexisting-version":
            assert _bindings(engine, [tool])[tool["message_uid"]][-1] == (sid, "version")

    if case == "text-then-cleared":
        view = [*head, call, dict(tool, content=PRUNED), *tail, new]
    for _ in range(2):
        with _open(path, restart=True) as engine:
            configure(engine, path)
            assert ingest_new_rows(engine, view) == []


@pytest.mark.parametrize(
    "condition",
    ["incoming-role", "stored-role", "session", "missing-call-id", "different-call-id",
     "different-tool-name", "non-string-content", "missing-message-id", "changed-text",
     "off", "shadow", "recognition-denied", "other-store", "stored-version"],
)
def test_saved_form_requires_bound_tool_identity(tmp_path, monkeypatch, condition):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", condition if condition in {"off", "shadow"} else "on")
    path = tmp_path / "store"
    with _open(path) as engine:
        tool = _group("target", 1, payload=SAVED)[1]
        stored = dict(tool, session_id=engine._session_id, store_id=1,
                      content=json.dumps(PARTS, sort_keys=True))
        kwargs = {}
        if condition == "incoming-role":
            tool["role"] = "assistant"
        elif condition == "stored-role":
            stored["role"] = "assistant"
        elif condition == "session":
            stored["session_id"] = "fork"
        elif condition == "missing-call-id":
            tool["tool_call_id"] = stored["tool_call_id"] = ""
        elif condition == "different-call-id":
            tool["tool_call_id"] = "another-call"
        elif condition == "different-tool-name":
            tool["tool_name"] = "other-tool"
        elif condition == "non-string-content":
            tool["content"] = [SAVED]
        elif condition == "missing-message-id":
            del tool["message_uid"]
        elif condition == "changed-text":
            tool["content"] = CHANGED
        elif condition == "shadow":
            # #1674 temporarily resolves UIDs in shadow. The image rule is still off.
            monkeypatch.setattr(engine, "_uid_recognition_enabled", lambda: True)
        elif condition == "recognition-denied":
            monkeypatch.setattr(engine, "_uid_recognition_enabled", lambda: False)
        elif condition == "other-store":
            kwargs = dict(store=engine._store, hermes_home=str(path), session_id=stored["session_id"],
                          conversation_id=engine._conversation_id)
        elif condition == "stored-version":
            kwargs["saved_form"] = False

        if condition != "changed-text" and hasattr(engine, "_uid_saved_forms"):
            def unexpected_read(row):
                pytest.fail(f"{condition} attempted to project a saved tool result")

            monkeypatch.setattr(engine, "_uid_saved_forms", unexpected_read)
        assert engine._host_uid_bytes_match([1], tool, {1: stored}, **kwargs) is None


def test_a_byte_match_takes_priority_over_saved_text(tmp_path, monkeypatch):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    path = tmp_path / "store"
    with _open(path) as engine:
        tool = _group("target", 1, payload=SAVED)[1]
        exact = dict(tool, store_id=2, session_id=engine._session_id)
        image = dict(exact, store_id=1, content=json.dumps(PARTS))
        assert engine._host_uid_bytes_match([1, 2], tool, {1: image, 2: exact}) == 2


def test_saved_form_cannot_use_another_calls_file(tmp_path, monkeypatch):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    path = tmp_path / "store"
    head, tail = talk("prefix", 6), talk("suffix", 4)
    source = _group("source", 1, payload=PARTS)
    with _open(path) as engine:
        configure(engine, path)
        stub = ingest_new_rows(engine, [*head, *source])[-1]["content"]
        call, tool = _group("target", 1, payload=stub)
        stored, = [row for row in ingest_new_rows(engine, [*head, *source, call, tool, *tail])
                   if row.get("tool_call_id") == tool["tool_call_id"]]
        assert stored["content"] == stub
        payload = load_externalized_payload(extract_externalized_ref(stub), config=engine._config,
                                            hermes_home=str(path))
        assert payload["tool_call_id"] == source[1]["tool_call_id"]
        assert payload["tool_call_id"] != stored["tool_call_id"]

    with _open(path, restart=True) as engine:
        configure(engine, path)
        incoming = dict(tool, content=SAVED)
        fresh = ingest_new_rows(engine, [*head, *source, call, incoming, *tail, _msg("new", "user")])
        assert [row["role"] for row in fresh] == ["tool", "user"]
        assert fresh[0]["tool_call_id"] == tool["tool_call_id"]
        assert fresh[0]["content"] == SAVED
        assert _bindings(engine, [tool])[tool["message_uid"]] == [
            (stored["store_id"], "canonical"), (fresh[0]["store_id"], "version"),
        ]


def test_externalized_saved_form_is_read_once_per_ingest(tmp_path, monkeypatch):
    from hermes_lcm import host_uid

    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    path = tmp_path / "store"
    call, tool = _group("target", 1, payload=PARTS)
    head, tail = talk("prefix", 6), talk("suffix", 4)
    with _open(path) as engine:
        configure(engine, path)
        engine.ingest(deepcopy([*head, call, tool, *tail]))
    reads = []
    load = host_uid.load_externalized_payload

    def observe(ref, **kwargs):
        reads.append(ref)
        return load(ref, **kwargs)

    monkeypatch.setattr(host_uid, "load_externalized_payload", observe)
    with _open(path, restart=True) as engine:
        configure(engine, path)
        view = [*head, call, dict(tool, content=SAVED), *tail, _msg("new", "user")]
        assert [row["role"] for row in ingest_new_rows(engine, view)] == ["user"]
        assert len(reads) == 1

    # The ref still names the original bytes, so a replacement file cannot establish a match.
    payload, = (path / "externalized").glob("*.json")
    original = json.loads(payload.read_text())
    original["content"] = json.dumps([dict(PARTS[0], text="A different screen"), PARTS[1]])
    payload.write_text(json.dumps(original))
    with _open(path, restart=True) as engine:
        configure(engine, path)
        before = len(reads)
        view = [*head, call, dict(tool, content="A different screen\n[screenshot]"), *tail, _msg("newer", "user")]
        fresh = ingest_new_rows(engine, view)
        assert [row["content"] for row in fresh if row["role"] == "tool"] == ["A different screen\n[screenshot]"]
        assert len(reads) == before + 1


@pytest.mark.parametrize("mode", ["on", "shadow", "off"])
def test_the_saved_form_is_compared_once_without_host_ids(tmp_path, monkeypatch, summaries, mode):
    """With ids `shadow` or `off`, a whole step is compared with its stored rows once; then its recorded form finds it."""
    from hermes_lcm import host_uid

    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    calls = []
    match = host_uid.HostUidShadowMixin._uid_saved_form_matches

    def counted(self, message, row):
        calls.append(mode)
        return match(self, message, row)

    monkeypatch.setattr(host_uid.HostUidShadowMixin, "_uid_saved_form_matches", counted)
    path = tmp_path / "store"
    call, tool = _group("target", 1, payload=PARTS)
    head, tail = talk("prefix", 10), talk("suffix", 4)
    with _open(path) as engine:
        configure(engine, path)
        engine.ingest(deepcopy([*head, call, tool, *tail]))
    for turn in range(2):
        with _open(path, restart=True) as engine:
            configure(engine, path)
            view = [*head, call, dict(tool, content=SAVED), *tail, _msg(f"new-{turn}", "user")]
            engine.ingest(deepcopy(view))
            engine.note_turn_complete()
            engine.compress(deepcopy(view), current_tokens=count_messages_tokens(view), force=True)
            assert [row["role"] for row in _rows(engine)].count("tool") == 1
    assert calls and (mode == "on" or len(calls) == 1), calls
