# ruff: noqa: F811  # Imported pytest fixture is intentionally injected by name.
"""#1068: OpenAI must not compact the chats that LCM-X compacts.

Hermes 1.0.3 and newer adds ``context_management`` to every request on a Codex sign-in. LCM-X takes that one entry out
through Hermes' ``llm_request`` middleware, but only for its own chats and never against an explicit ``true``.
"""
import copy
import sys
from pathlib import Path

import pytest

from tests.test_issue_1931_delegate_children import DELEGATE, Agent, host  # noqa: F401
from tests.test_issue_622_slow_load import _Ctx

ENTRY = {"type": "compaction", "compact_threshold": 195808}
OTHER = {"type": "something_else", "keep": 1}
ITEM = {"type": "compaction", "id": "cmp_1", "encrypted_content": "sealed"}
THOUGHT = {"type": "reasoning", "id": "rs_1", "encrypted_content": "thought"}
CALL = {"provider": "openai-codex", "api_mode": "codex_responses", "model": "gpt-5.6", "platform": "cli",
        "task_id": "t", "turn_id": "1", "api_request_id": "r", "base_url": "https://chatgpt.com/backend-api/codex"}


def request(*entries):
    return {"model": "gpt-5.6", "input": [{"role": "user", "content": "hello"}], "store": False,
            **({"context_management": list(entries)} if entries else {})}


@pytest.fixture
def lcm(host, monkeypatch):
    """The plugin on a host with the middleware API: ``send`` runs one request through what LCM-X registered."""
    middleware = []
    monkeypatch.setattr(_Ctx, "register_middleware", lambda self, kind, callback: middleware.append((kind, callback)),
                        raising=False)
    load, clone = host
    ctx, module = load()
    chat = clone(ctx)
    chat.on_session_start("chat", platform="cli", context_length=200_000)

    class Host:
        def __init__(self):
            self.ctx, self.module, self.clone, self.chat, self.middleware = ctx, module, clone, chat, middleware

        def set(self, value):
            config = {"compression": {"codex_responses_native": value}}
            monkeypatch.setattr(sys.modules["hermes_cli.config"], "load_config", lambda: config, raising=False)

        def send(self, body, session_id="chat"):
            before = copy.deepcopy(body)
            [(kind, callback)] = middleware
            assert kind == "llm_request"
            answer = callback(request=body, original_request=before, session_id=session_id, **CALL)
            assert body == before  # the given request is never edited
            return body if answer is None else answer["request"]

    made = Host()
    made.set("auto")
    return made


def test_only_openais_entry_goes(lcm):
    assert lcm.send(request(ENTRY)) == request()  # an empty list means the key goes
    assert lcm.send(request(OTHER, ENTRY)) == request(OTHER)
    for untouched in (request(), request(OTHER), {**request(), "context_management": None}, {}):
        assert lcm.send(untouched) is untouched


@pytest.mark.parametrize("value", [True, "true", " On ", "1", 1])
def test_the_users_own_true_stays_and_is_said_once(lcm, value, caplog):
    lcm.set(value)
    with caplog.at_level("WARNING"):
        for _ in range(3):
            assert lcm.send(request(ENTRY)) == request(ENTRY)
    said = [record.getMessage() for record in caplog.records if "OpenAI's own compaction" in record.getMessage()]
    assert len(said) == 1 and "compression.codex_responses_native: false" in said[0]


@pytest.mark.parametrize("value", ["auto", " AUTO ", False, "false", None, 1.5])
def test_anything_but_an_explicit_true_is_kept_out(lcm, value):
    lcm.set(value)
    assert lcm.send(request(ENTRY)) == request()


def test_chats_lcm_does_not_run_keep_it(lcm, monkeypatch):
    assert lcm.send(request(ENTRY), session_id="a chat of another engine") == request(ENTRY)
    assert lcm.send(request(ENTRY), session_id="") == request(ENTRY)
    own_engine = lcm.clone(lcm.ctx)
    child = Agent("child", parent="chat", **DELEGATE)
    child.start(own_engine)
    assert own_engine._session_id_bypasses_lcm("child")
    assert lcm.send(request(ENTRY), session_id="child") == request(ENTRY)
    assert lcm.send(request(ENTRY)) == request()  # its parent's chat still goes without
    monkeypatch.setattr(lcm.chat, "_session_ignored", True)  # an ignored session is compacted by Hermes' own compressor
    assert lcm.send(request(ENTRY)) == request(ENTRY)


def test_an_error_leaves_the_request_alone(lcm, monkeypatch):
    def broken(**_):
        raise RuntimeError("registry")

    monkeypatch.setattr(lcm.module("native_compaction"), "resolve_active_lcm_engine", broken)
    assert lcm.send(request(ENTRY)) == request(ENTRY)


def test_the_manifest_declares_the_middleware(lcm):
    manifest = (Path(lcm.module("native_compaction").__file__).parent / "plugin.yaml").read_text(encoding="utf-8")
    assert [kind for kind, _ in lcm.middleware] == ["llm_request"]
    assert "\nprovides_middleware:\n  - llm_request\n" in manifest  # the catalog asks for every kind it registers


def test_doctor_and_log_use_the_same_words(lcm, caplog):
    def line():
        text = lcm.module("command").handle_lcm_command("doctor", lcm.chat)
        return next(row for row in text.splitlines() if row.startswith("openai_own_compaction: ")), text

    assert line()[0] == "openai_own_compaction: pass kept out of the chats LCM-X runs"
    lcm.set(False)
    assert line()[0] == "openai_own_compaction: pass off by your own setting (compression.codex_responses_native: false)"
    lcm.set(True)
    with caplog.at_level("WARNING"):
        lcm.send(request(ENTRY))
    words, text = line()
    assert words.startswith("openai_own_compaction: warn on by your own setting")
    assert words.removeprefix("openai_own_compaction: warn ") in caplog.text
    assert "With a Codex sign-in, or an OpenAI key with GPT-5.6, OpenAI compacts the chat" in words  # Hermes asks nobody else
    assert ("- with a Codex sign-in, or an OpenAI key with GPT-5.6: set compression.codex_responses_native: false in Hermes' "
            "config.yaml and restart Hermes") in text


def test_a_host_without_the_middleware_gets_only_the_warning(host, monkeypatch, caplog):
    load, clone = host
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "load_config",
                        lambda: {"compression": {"codex_responses_native": "auto"}}, raising=False)
    with caplog.at_level("WARNING"):
        ctx, module = load()
    assert not hasattr(ctx, "register_middleware") and ctx.offered is not None
    assert "OpenAI's own compaction: this Hermes cannot keep it out" in caplog.text
    engine = clone(ctx)
    engine.on_session_start("chat", platform="cli", context_length=200_000)
    assert "openai_own_compaction: warn this Hermes cannot keep it out" in module("command").handle_lcm_command(
        "doctor", engine)


def test_another_engines_process_registers_nothing(host, monkeypatch):
    middleware = []
    monkeypatch.setattr(_Ctx, "register_middleware", lambda self, *a: middleware.append(a), raising=False)
    monkeypatch.setattr(_Ctx, "register_context_engine", lambda self, engine: setattr(self, "offered", engine))
    load, _ = host  # Hermes keeps the engine slot for something else
    ctx, _ = load()
    assert ctx._manager._context_engine is None and middleware == []


# --- a chat that got OpenAI's item before the update ---


def old_chat(item_at, turns=40, beside=(THOUGHT,)):
    rows = []
    for i in range(turns):
        rows += [{"role": "user", "content": f"[q{i}] " + "alpha beta gamma delta " * 40},
                 {"role": "assistant", "content": f"[a{i}] " + "epsilon zeta eta theta " * 40}]
    rows[2 * item_at + 1]["codex_reasoning_items"] = [*beside, ITEM]
    return rows


def compacts(lcm, monkeypatch):
    """The chat compacts for real, in small steps, with a stand-in summary."""
    chat, summaries = lcm.chat, iter(range(1, 1000))
    monkeypatch.setattr(sys.modules[type(chat).__module__], "summarize_with_escalation",
                        lambda *a, **k: (f"Summary {next(summaries)}.\nExpand for details about: turns", 1))
    chat._config.fresh_tail_count, chat._config.leaf_chunk_tokens = 4, 400
    chat.threshold_tokens = 5_000
    return chat


def items(rows):
    return [item for row in rows for item in row.get("codex_reasoning_items", ()) if item["type"] == "compaction"]


@pytest.mark.parametrize("item_at, by_hand, beside", [
    (10, False, (THOUGHT,)), (39, False, (THOUGHT,)), (39, False, ()), (39, True, (THOUGHT,))],
    ids=["behind the fresh tail", "in the fresh tail", "alone in its row", "/compress"])
def test_an_old_item_leaves_with_the_first_compaction(lcm, monkeypatch, item_at, by_hand, beside):
    chat = compacts(lcm, monkeypatch)
    rows = old_chat(item_at, beside=beside)
    given = copy.deepcopy(rows)
    assert by_hand or chat.should_compress_preflight(rows)
    # Hermes counts only what it sends beside the item: far under the limit.
    out = chat.compress(rows, current_tokens=1_200, force=by_hand)
    assert chat._last_compression_status == "compacted" and len(out) < len(rows)
    assert not items(out) and items(rows) == items(given) == [ITEM]
    if item_at == 39:  # only the sealed item goes, the model's own reasoning stays
        plain = {key: value for key, value in given[-1].items() if key != "codex_reasoning_items"}
        assert out[-1] == ({**plain, "codex_reasoning_items": [THOUGHT]} if beside else plain)
    # The next turn matches every row LCM-X already stored: nothing double, nothing missing.
    out += [{"role": "user", "content": "[q40] next"}, {"role": "assistant", "content": "[a40] answer"}]
    chat.ingest(out)
    stored = [row["content"] for row in chat._store.get_session_messages("chat")]
    assert stored == [row["content"] for row in given] + ["[q40] next", "[a40] answer"]


def test_the_count_can_come_by_position(lcm, monkeypatch):
    chat = compacts(lcm, monkeypatch)
    rows = old_chat(39)
    assert chat.should_compress_preflight(rows)
    out = chat.compress(rows, 1_200)
    assert chat._last_compression_status == "compacted" and not items(out)


def test_an_old_item_stays_until_summaries_hold_what_only_it_held(lcm, monkeypatch):
    chat, native = compacts(lcm, monkeypatch), lcm.module("native_compaction")
    rows = old_chat(39)
    chat.ingest(rows)
    view = rows[20:]  # while OpenAI compacted, these 20 rows left the list without a summary
    assert native.summaries_replaced_it(chat, rows) and not native.summaries_replaced_it(chat, view)
    with monkeypatch.context() as partly:  # a pass that covers only a part of them
        partly.setattr(native, "summaries_replaced_it", lambda engine, messages: False)
        view = chat.compress(view, current_tokens=1_200, force=True)
        assert chat._last_compression_status == "compacted" and items(view) == [ITEM]
    assert native.summaries_replaced_it(chat, view)
    monkeypatch.setattr(chat, "_store", None)  # unknown: the item stays
    assert not native.summaries_replaced_it(chat, view)


def test_an_old_item_stays_while_a_single_row_is_hidden(lcm, monkeypatch):
    chat, native = compacts(lcm, monkeypatch), lcm.module("native_compaction")
    calls = [row for n in range(8) for row in (
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c{n}", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a"}'}}]},
        {"role": "tool", "tool_call_id": f"c{n}", "tool_name": "read_file", "content": f"[r{n}] " + "iota kappa " * 90})]
    view = [{"role": "system", "content": "You are an agent."}, {"role": "user", "content": "[q0] go on"}, *calls]
    for _ in range(2):
        view = chat.compress(view, current_tokens=1_200, force=True)
    # LCM-X keeps the question of a long turn in the list, although a summary covers it already.
    assert len(view) == 6 and view[1]["content"] == "[q0] go on" and view[2]["content"].startswith("[Recent Summary")
    view += [{"role": "assistant", "content": "[a0] answer"}, {"role": "assistant", "content": "[sent] parcel"},
             {"role": "user", "content": "Explain CONTEXT SUMMARY"}]  # a person's words that read like a row of LCM-X
    chat.ingest(view)
    assert native.summaries_replaced_it(chat, view)
    # Neither the kept question nor LCM-X's note at the system prompt may stand in for a row that is not in the list.
    for hidden in (view[-1:], view[-2:], view[-2:-1], view[3:4]):
        assert not native.summaries_replaced_it(chat, [row for row in view if row not in hidden])
    # Hermes shows two neighbouring answers as one row; that keeps the item until the row is summarised itself.
    joined = {**view[-3], "content": "[a0] answer\n[sent] parcel"}
    assert not native.summaries_replaced_it(chat, [*view[:-3], joined, view[-1]])


def test_an_old_item_stays_while_the_user_wants_it(lcm, monkeypatch):
    native = lcm.module("native_compaction")
    assert native.has_old_item(old_chat(3)) and not native.has_old_item(old_chat(3)[:4])
    for value in (True, False):  # OpenAI compacts on purpose, or Hermes ignores the item by itself
        lcm.set(value)
        assert not native.has_old_item(old_chat(3))
    monkeypatch.setattr(native, "_host_setting", lambda: "")  # it cannot be read: as with Hermes' default
    assert native.has_old_item(old_chat(3))
    monkeypatch.setattr(native, "_registered", False)  # this Hermes asks OpenAI again with every request
    assert not native.has_old_item(old_chat(3))
