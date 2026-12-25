# ruff: noqa: F811  # Imported pytest fixture is intentionally injected by name.
"""#900: a session-scoped Hermes prompt section without replay scaffold grammar."""

import hashlib
import importlib
import logging
import re
import sqlite3
import threading

import pytest

from tests.conftest import _MAINTENANCE_SCHEDULERS, _wait_scheduler_idle
from tests.test_issue_1931_delegate_children import DELEGATE, Agent as DelegatedAgent, host as delegate_host  # noqa: F401
from tests.test_issue_622_slow_load import _Ctx as HostContext
from tests.test_packaging_install import (
    _ensure_agent_context_engine_importable,
    _load_plugin_entrypoint_module,
)


PHRASE = "This conversation uses Lossless Context Management (LCM)"


class LegacyContext:
    context_engine_tool_handlers_receive_messages = True

    def __init__(self):
        self.engine = None
        self.calls = []

    def register_context_engine(self, engine):
        self.engine = engine
        self.calls.append(("engine", engine.name))

    def register_hook(self, name, callback):
        self.calls.append(("hook", name))

    def register_skill(self, name, path, description=""):
        self.calls.append(("skill", name))

    def register_tool(self, **kwargs):
        self.calls.append(("tool", kwargs["name"]))

    def register_command(self, name, callback, description="", args_hint=""):
        self.calls.append(("command", name))


class SectionContext(LegacyContext):
    def __init__(self):
        super().__init__()
        self.sections = []

    def register_system_prompt_section(self, section_id, content, position="after_memory"):
        self.sections.append((section_id, content, position))


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    _ensure_agent_context_engine_importable(monkeypatch)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("LCM_DATABASE_PATH", raising=False)
    monkeypatch.setenv("LCM_EMBEDDINGS_ENABLED", "false")
    monkeypatch.setenv("LCM_ENABLE_SLASH_COMMAND", "true")
    monkeypatch.delenv("LCM_DISABLED_TOOLS", raising=False)
    module = _load_plugin_entrypoint_module("hermes_lcm_issue_900")
    # As conftest.py does it for hermes_lcm: else the tests would see the zone of the machine they run on.
    monkeypatch.setattr(importlib.import_module("hermes_lcm_issue_900.rollup_periods"), "host_zone", lambda config: ("UTC", "this machine"))
    schedulers = importlib.import_module("hermes_lcm_issue_900.maintenance_scheduler")
    contexts = []

    def register(ctx):
        contexts.append(ctx)
        module.register(ctx)
        return ctx

    yield module, register
    for ctx in contexts:
        if ctx.engine is not None:
            ctx.engine.shutdown()
    # conftest.py waits for the threads of hermes_lcm only. One of this copy that outlives its test would make a store in the
    # folder of the next, which can have the same path: a store without a zone of its own.
    for name in _MAINTENANCE_SCHEDULERS:
        assert _wait_scheduler_idle(getattr(schedulers, name), 60), f"{name} is still at work"


def test_u1_registers_one_callable_section(plugin):
    module, register = plugin
    ctx = register(SectionContext())
    assert len(ctx.sections) == 1
    section_id, content, position = ctx.sections[0]
    assert section_id == "lcm-x"
    assert re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,127}", section_id)
    assert position == "after_memory"
    assert callable(content)
    ctx.engine.on_session_start("bound", platform="cli")
    text = content({"session_id": "bound"})
    assert text == module.LCM_SYSTEM_PROMPT_NOTE
    assert len(text) <= 700 < 4000
    assert PHRASE in text
    assert "[Note:" not in text
    assert "Earlier turns have been compacted into hierarchical summaries below." not in text


@pytest.mark.parametrize("guidance,disabled", [("v1", "lcm_recall"), ("look", "lcm_expand")])
def test_prompt_callback_survives_package_eviction(plugin, monkeypatch, guidance, disabled):
    from pathlib import Path
    import sys

    module, register = plugin
    monkeypatch.setenv("LCM_RECALL_GUIDANCE", guidance)
    ctx = register(SectionContext())
    ctx.engine.get_tool_schemas()
    ctx.engine.on_session_start("bound", platform="cli")
    content = ctx.sections[0][1]
    root = Path(module.__file__).resolve().parent
    monkeypatch.setattr(sys, "path", [p for p in sys.path if Path(p).resolve() != root])
    for name in list(sys.modules):
        if name == module.__name__ or name.startswith(module.__name__ + "."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.delitem(sys.modules, "config", raising=False)
    monkeypatch.setenv("LCM_DISABLED_TOOLS", disabled)
    note = module.lcm_system_prompt_note({disabled})
    assert content({"session_id": "bound"}) == (
        f"{note}\n\n{module.LCM_WHEN_TO_LOOK_NOTE}" if guidance == "look" else note)


def test_u2_resolves_only_lcm_sessions_and_fails_empty(plugin, monkeypatch):
    module, register = plugin
    ctx = register(SectionContext())
    content = ctx.sections[0][1]
    registry = importlib.import_module(f"{module.__name__}.engine_registry")
    assert registry.resolve_active_lcm_engine(session_id="bound") is None
    assert content({"session_id": "bound"}) == ""
    assert content({}) == ""
    ctx.engine.on_session_start("bound", platform="cli")
    assert registry.resolve_active_lcm_engine(session_id="bound") is ctx.engine
    assert content({"session_id": "bound"}) == module.LCM_SYSTEM_PROMPT_NOTE
    assert content({"session_id": "other"}) == ""
    # Keep a strong reference: the registry holds weak values.
    class OtherEngine:
        pass
    other_engine = OtherEngine()
    other_engine.name = "other-context-engine"
    other_engine._session_id = "other"
    other_engine.ingest = None
    monkeypatch.setitem(registry._ACTIVE_ENGINES_BY_SESSION_ID, "other", other_engine)
    assert content({"session_id": "other"}) == ""

    def broken_resolution(*args, **kwargs):
        raise RuntimeError("resolution failed")

    monkeypatch.setattr(registry, "resolve_active_lcm_engine", broken_resolution)
    assert content({"session_id": "bound"}) == ""


@pytest.mark.parametrize("setting,pattern,session_id", [
    ("LCM_IGNORE_SESSION_PATTERNS", "ignored", "ignored"),
    ("LCM_STATELESS_SESSION_PATTERNS", "stateless", "stateless"),
    ("LCM_IGNORE_SESSION_PATTERNS", "cli:ignored", "ignored"),
    ("LCM_STATELESS_SESSION_PATTERNS", "cli:stateless", "stateless"),
])
def test_section_omits_bypassed_session_by_requested_id(plugin, monkeypatch, setting, pattern, session_id):
    module, register = plugin
    monkeypatch.setenv(setting, pattern)
    ctx = register(SectionContext())
    content = ctx.sections[0][1]
    registry = importlib.import_module(f"{module.__name__}.engine_registry")
    ctx.engine.on_session_start("ordinary", platform="cli")
    assert content({"session_id": "ordinary"}) == module.LCM_SYSTEM_PROMPT_NOTE
    ctx.engine.on_session_start(session_id, platform="cli")
    assert registry.resolve_active_lcm_engine(session_id=session_id) is ctx.engine
    assert ctx.engine.side_channel_active
    assert not ctx.engine.current_session_ignored
    assert not ctx.engine.current_session_stateless
    assert content({"session_id": session_id}) == ""
    assert content({"session_id": "ordinary"}) == module.LCM_SYSTEM_PROMPT_NOTE


def test_all_enabled_note_is_byte_identical(plugin):
    module, _ = plugin
    assert module.lcm_system_prompt_note(set()) == module.LCM_SYSTEM_PROMPT_NOTE


def test_section_omits_active_auxiliary_session(plugin):
    module, register = plugin
    ctx = register(SectionContext())
    ctx.engine.on_session_start("auxiliary-child", platform="cli")
    ctx.engine._mark_thread_context_stateless("auxiliary-child")
    registry = importlib.import_module(f"{module.__name__}.engine_registry")
    assert registry.resolve_active_lcm_engine(session_id="auxiliary-child") is ctx.engine
    assert ctx.engine._thread_context_stateless()
    assert not ctx.engine._session_id_matches_lcm_bypass_filters("auxiliary-child", platform="cli")

    assert ctx.sections[0][1]({"session_id": "auxiliary-child"}) == ""


@pytest.mark.parametrize("setting", ["LCM_IGNORE_SESSION_PATTERNS", "LCM_STATELESS_SESSION_PATTERNS"])
def test_section_omits_rotated_bypass_session(plugin, monkeypatch, setting):
    _, register = plugin
    monkeypatch.setenv(setting, "bypassed-old")
    ctx = register(SectionContext())
    ctx.engine.on_session_start("bypassed-old", platform="cli")
    ctx.engine.on_session_start(
        "rotated-child", boundary_reason="compression", old_session_id="bypassed-old", platform="cli",
    )
    assert ctx.engine._has_lcm_bypass_lineage_session("rotated-child", platform="cli")
    assert ctx.engine._lcm_session_last_bypassed["rotated-child"]
    assert not ctx.engine._session_id_matches_lcm_bypass_filters("rotated-child", platform="cli")

    assert ctx.sections[0][1]({"session_id": "rotated-child"}) == ""


@pytest.mark.parametrize("setting", ["LCM_IGNORE_SESSION_PATTERNS", "LCM_STATELESS_SESSION_PATTERNS"])
def test_section_keeps_note_when_ended_bypass_child_id_is_reused_normally(plugin, monkeypatch, setting):
    module, register = plugin
    monkeypatch.setenv(setting, "bypassed-old")
    ctx = register(SectionContext())
    ctx.engine.on_session_start("bypassed-old", platform="cli")
    ctx.engine.on_session_start(
        "rotated-child", boundary_reason="compression", old_session_id="bypassed-old", platform="cli",
    )
    ctx.engine.on_session_end("rotated-child", [{"role": "user", "content": "bypass child end"}])
    ctx.engine.on_session_start("rotated-child", platform="cli")
    assert ctx.engine._has_lcm_bypass_lineage_session("rotated-child", platform="cli")
    assert ctx.engine._lcm_session_last_bypassed["rotated-child"] is False
    assert not ctx.engine._bypasses_lcm_context_management()

    assert ctx.sections[0][1]({"session_id": "rotated-child"}) == module.LCM_SYSTEM_PROMPT_NOTE


def test_section_keeps_foreground_note_while_auxiliary_child_is_active(plugin):
    module, register = plugin
    ctx = register(SectionContext())
    ctx.engine.on_session_start("foreground", platform="cli")
    ctx.engine._mark_thread_context_stateless("auxiliary-child")
    assert ctx.engine._thread_context_stateless()
    assert "auxiliary-child" in ctx.engine._active_auxiliary_session_ids()

    assert ctx.sections[0][1]({"session_id": "foreground"}) == module.LCM_SYSTEM_PROMPT_NOTE


@pytest.mark.parametrize("disabled", [
    {"lcm_expand"}, {"lcm_grep"}, {"lcm_describe"}, {"lcm_recall"},
    {"lcm_recall", "lcm_grep", "lcm_describe", "lcm_expand"},
])
def test_section_names_only_enabled_tools(plugin, monkeypatch, disabled):
    module, register = plugin
    monkeypatch.setenv("LCM_DISABLED_TOOLS", ",".join(sorted(disabled)))
    ctx = register(SectionContext())
    ctx.engine.on_session_start("ordinary", platform="cli")
    text = ctx.sections[0][1]({"session_id": "ordinary"})
    assert PHRASE in text
    assert text == module.lcm_system_prompt_note(disabled)
    for name in {"lcm_recall", "lcm_grep", "lcm_describe", "lcm_expand"}:
        assert (name in text) == (name not in disabled)
    assert ('An "Externalized tool output"' in text) == ("lcm_expand" not in disabled)
    assert ("externalized_ref=" in text) == ("lcm_expand" not in disabled)
    assert ("Tools: " in text) == (len(disabled) < 4)


def test_prompt_section_does_not_wait_for_stable_use_lock(plugin):
    module, register = plugin
    ctx = register(SectionContext())
    ctx.engine.on_session_start("bound", platform="cli")
    content = ctx.sections[0][1]
    locked = threading.Event()
    release = threading.Event()
    rendered = threading.Event()
    results = []

    def hold_lock():
        with ctx.engine._stable_use_lock:
            locked.set()
            release.wait(600)  # Outlast the caller's backstop so releasing cannot hide a deadlock.

    def render():
        results.append(content({"session_id": "bound"}))
        rendered.set()

    holder = threading.Thread(target=hold_lock)
    caller = threading.Thread(target=render)
    holder.start()
    try:
        assert locked.wait(60), "lock holder did not start"
        caller.start()
        assert rendered.wait(60), "prompt section waited on the stable-use lock"
        assert results == [module.LCM_SYSTEM_PROMPT_NOTE]
    finally:
        release.set()
        holder.join(600)
        if caller.ident is not None:
            caller.join(60)
    assert not holder.is_alive()
    assert not caller.is_alive()


def test_u3_older_host_keeps_all_other_registrations(plugin, caplog):
    _, register = plugin
    modern = register(SectionContext())
    with caplog.at_level(logging.INFO):
        legacy = register(LegacyContext())
    assert legacy.calls == modern.calls
    assert ("hook", "pre_llm_call") in legacy.calls
    assert ("hook", "post_llm_call") in legacy.calls
    assert ("command", "lcm") in legacy.calls
    assert sum("system-prompt section unavailable" in record.message for record in caplog.records) == 1


@pytest.mark.parametrize("error", [TypeError, ValueError])
def test_registration_rejection_logs_once_and_continues(plugin, caplog, error):
    _, register = plugin

    class RejectingContext(SectionContext):
        def register_system_prompt_section(self, *args, **kwargs):
            raise error("unsupported section")

    modern = register(SectionContext())
    with caplog.at_level(logging.INFO):
        rejected = register(RejectingContext())
    assert rejected.calls == modern.calls
    assert sum("system-prompt section unavailable" in record.message for record in caplog.records) == 1


def test_inactive_plugin_does_not_register_section(plugin, monkeypatch):
    module, register = plugin
    monkeypatch.setattr(module, "_engine_took_slot", lambda *args: False)
    assert register(SectionContext()).sections == []


@pytest.mark.parametrize("blocks", [False, True])
def test_u4_host_prompt_with_section_is_not_replay_scaffold(plugin, blocks):
    module, register = plugin
    ctx = register(SectionContext())
    ctx.engine.on_session_start("bound", platform="cli")
    text = "Ordinary host instructions. " * 200 + "\n## Plugin Context: lcm-x\n" + module.LCM_SYSTEM_PROMPT_NOTE
    content = [{"type": "text", "text": text}] if blocks else text
    system = {"role": "system", "content": content}
    engine = ctx.engine
    assert not engine._is_replayed_context_scaffold_message(system)
    assert not engine._is_lcm_emitted_head_row(system, 10**9)
    summary = {"role": "user", "content": "[Recent Summary (d0, node 1)]\nHistory\n[Expand for details: node 1]"}
    # A summary is present so a missing summary cannot explain the empty digest.
    assert engine._replay_snapshot_digest([system, summary], require_lcm_system_note=False)
    assert engine._replay_snapshot_digest([system, summary], require_lcm_system_note=True) == ""


@pytest.mark.parametrize("blocks", [False, True])
def test_u5_assembly_does_not_append_second_note(plugin, blocks):
    module, register = plugin
    ctx = register(SectionContext())
    ctx.engine.on_session_start("bound", platform="cli")
    text = "Ordinary host prompt.\n\n" + module.LCM_SYSTEM_PROMPT_NOTE
    content = [{"type": "text", "text": text}] if blocks else text
    system = {"role": "system", "content": content}
    assembled = ctx.engine._assemble_context(
        system, [{"role": "user", "content": "A fresh turn."}], persist=False,
    )
    assert assembled[0]["content"] == content
    assert text.count(PHRASE) == 1
    assert system["content"] == content


def test_engine_only_context_logs_each_missing_registration_and_continues(plugin, caplog):
    """#3586: registrations are no longer probed first; each one's try/except logs a missing method and moves on."""
    _, register = plugin

    class EngineOnlyContext:
        context_engine_tool_handlers_receive_messages = True

        def __init__(self):
            self.engine = None
            self.calls = []

        def register_context_engine(self, engine):
            self.engine = engine
            self.calls.append(("engine", engine.name))

    with caplog.at_level(logging.DEBUG):
        ctx = register(EngineOnlyContext())
    assert ctx.calls == [("engine", ctx.engine.name)]
    assert "LCM bundled skill registration did not complete" in caplog.text
    assert "system-prompt section unavailable" in caplog.text
    assert "LCM could not register post_llm_call hook" in caplog.text


def _section(plugin, monkeypatch, guidance, session_id="ordinary", *, tools=True, **env):
    """The section of a new chat, made as Hermes makes it: first the tools, if the chat gets them, then the start."""
    module, register = plugin
    if guidance is None:
        monkeypatch.delenv("LCM_RECALL_GUIDANCE", raising=False)
    else:
        monkeypatch.setenv("LCM_RECALL_GUIDANCE", guidance)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    ctx = register(SectionContext())
    if tools:
        ctx.engine.get_tool_schemas()
    ctx.engine.on_session_start(session_id, platform="cli")
    return module, ctx, ctx.sections[0][1]({"session_id": session_id})


@pytest.mark.parametrize("guidance", ["v1", "v2", "nonsense"])
def test_only_look_changes_the_section(plugin, monkeypatch, guidance):
    module, _, text = _section(plugin, monkeypatch, guidance)
    assert text == module.LCM_SYSTEM_PROMPT_NOTE


@pytest.mark.parametrize("guidance", [None, "", "look", " Look "])  # it is the default
def test_look_puts_the_measured_paragraph_behind_the_note(plugin, monkeypatch, guidance):
    module, _, text = _section(plugin, monkeypatch, guidance)
    note, paragraph = text.split("\n\n")
    assert note == module.LCM_SYSTEM_PROMPT_NOTE
    # The digest of the file that was measured (it ends in a newline). Another text needs another measurement.
    assert hashlib.sha256(f"{paragraph}\n".encode()).hexdigest() == (
        "4eac666d394574f6ab099e077a6604fbf3531d5ffbda2f6525d9327ed5385ba0")
    assert len(text) <= 4000  # Hermes refuses a longer section, and the note would go with it


@pytest.mark.parametrize("value,looks", [("look", True), ("v1", False), ("v2", False), ("nonsense", False)])
def test_guidance_from_the_hermes_config_file(plugin, monkeypatch, tmp_path, value, looks):
    (tmp_path / "home").mkdir(exist_ok=True)
    (tmp_path / "home" / "config.yaml").write_text(f"lcm:\n  recall_guidance: {value}\n", encoding="utf-8")
    module, _, text = _section(plugin, monkeypatch, None)
    assert text == module.LCM_SYSTEM_PROMPT_NOTE + (f"\n\n{module.LCM_WHEN_TO_LOOK_NOTE}" if looks else "")


def test_the_default_section_fits_into_what_hermes_gives_a_plugin(plugin, monkeypatch):
    """Hermes 1.0.7 leaves out a section over 4,000 characters, and one that no longer fits into the 8,000 that all
    plugins have together (hermes_cli/plugins_dispatch.py); it cuts nothing. LCM-X keeps to half of its own share."""
    # The longest form: a store in local days has the sentence about days as well.
    module, _, text = _section(plugin, monkeypatch, None, LCM_LOCAL_DAYS="true", LCM_SUMMARY_TIME_ZONE="Asia/Bangkok")
    assert module.LCM_WHEN_TO_LOOK_NOTE in text and text.endswith(module.LCM_ASK_THE_DAY_FIRST_NOTE)
    framed = f"## Plugin Context: lcm-x\n<!-- hermes-plugin-section-chars:{len(text)} -->\n\n{text}"
    assert len(text) <= 2000 and len(framed) <= 2100


@pytest.mark.parametrize("guidance", [None, "look"])
def test_look_says_nothing_in_a_chat_without_the_tools(plugin, monkeypatch, guidance):
    """`platform_toolsets: {telegram: []}` or a scheduled job with a tool list of its own: Hermes gives such a chat no
    lcm_* tool and doesn't ask the engine for them."""
    module, ctx, text = _section(plugin, monkeypatch, guidance, tools=False)
    assert text == module.LCM_SYSTEM_PROMPT_NOTE
    # Each agent has an engine of its own, so another chat's tools don't count.
    ctx.engine.get_tool_schemas()
    other = ctx.engine.clone_for_agent()
    try:
        other.on_session_start("other", platform="cli")
        assert ctx.sections[0][1]({"session_id": "other"}) == module.LCM_SYSTEM_PROMPT_NOTE
    finally:
        other.shutdown()


def test_each_session_gets_the_setting_of_its_own_engine(plugin, monkeypatch):
    module, looking, text = _section(plugin, monkeypatch, "look", "looking")
    _, plain, note = _section(plugin, monkeypatch, "v1", "plain")
    assert (text, note) == (f"{note}\n\n{module.LCM_WHEN_TO_LOOK_NOTE}", module.LCM_SYSTEM_PROMPT_NOTE)
    assert looking.sections[0][1]({"session_id": "plain"}) == note
    assert plain.sections[0][1]({"session_id": "looking"}) == text


@pytest.mark.parametrize("disabled,kept", [
    ("lcm_recall", False), ("lcm_grep", False), ("lcm_describe,lcm_expand", True),
])
def test_look_needs_the_two_tools_it_names(plugin, monkeypatch, disabled, kept):
    module, _, text = _section(plugin, monkeypatch, "look", LCM_DISABLED_TOOLS=disabled)
    note = module.lcm_system_prompt_note(set(disabled.split(",")))
    assert text == (f"{note}\n\n{module.LCM_WHEN_TO_LOOK_NOTE}" if kept else note)


def test_look_says_nothing_in_a_session_lcm_leaves_alone(plugin, monkeypatch):
    _, ctx, text = _section(plugin, monkeypatch, "look", "stateless", LCM_STATELESS_SESSION_PATTERNS="stateless")
    assert text == ""
    ctx.engine.on_session_start("auxiliary-child", platform="cli")
    assert ctx.sections[0][1]({"session_id": "auxiliary-child"}) != ""
    ctx.engine._mark_thread_context_stateless("auxiliary-child")
    assert ctx.sections[0][1]({"session_id": "auxiliary-child"}) == ""


def test_look_says_nothing_to_a_delegated_agent(monkeypatch, delegate_host):
    load, clone = delegate_host
    sections = {}
    monkeypatch.setattr(HostContext, "register_system_prompt_section",
                        lambda self, name, content: sections.update({name: content}), raising=False)
    monkeypatch.delenv("LCM_RECALL_GUIDANCE", raising=False)
    ctx, _ = load()
    parent, engine = clone(ctx), clone(ctx)
    parent.get_tool_schemas()
    parent.on_session_start("parent", platform="cli")
    engine.get_tool_schemas()
    DelegatedAgent("child", **DELEGATE).start(engine)
    assert "When to look. " in sections["lcm-x"]({"session_id": "parent"})
    assert sections["lcm-x"]({"session_id": "child"}) == ""


def test_look_is_no_replay_scaffold_and_no_second_note(plugin, monkeypatch):
    _, ctx, text = _section(plugin, monkeypatch, "look")
    system = {"role": "system", "content": "Host prompt.\n\n## Plugin Context: lcm-x\n" + text}
    assert not ctx.engine._is_replayed_context_scaffold_message(system)
    assert not ctx.engine._is_lcm_emitted_head_row(system, 10**9)
    assembled = ctx.engine._assemble_context(system, [{"role": "user", "content": "A fresh turn."}], persist=False)
    assert assembled[0]["content"] == system["content"]


# -- "ask the day first": one sentence where the store counts in the person's own days (#3280) ----------------------

@pytest.fixture
def host_zone(plugin, monkeypatch):
    """Sets the zone in which Hermes tells the agent the date, as a store that is opened empty asks for it."""
    periods = importlib.import_module(f"{plugin[0].__name__}.rollup_periods")
    monkeypatch.setattr(periods, "_opened_stores", {})  # a new process: pytest may give two tests the same path

    def say(name):
        monkeypatch.setattr(periods, "host_zone", lambda config: (name, "Hermes' `timezone`"))

    say("Asia/Bangkok")
    return say


def _older_store(home):
    """A store that an older release left with one message and without a zone."""
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.engine import LCMEngine

    home.mkdir(exist_ok=True)
    engine = LCMEngine(config=LCMConfig(database_path=str(home / "lcm.db"), embeddings_enabled=False,
                                        temporal_rollups_enabled=False), hermes_home=str(home))
    engine._ensure_storage()
    with engine._dag.connection as conn:
        conn.execute("INSERT INTO messages(session_id, role, content, timestamp) VALUES ('s', 'user', 'Hello.', 1.0)")
    engine.shutdown()


@pytest.mark.parametrize("guidance", ["v1", "look"])
def test_a_store_in_the_persons_own_days_asks_the_day_first(plugin, monkeypatch, host_zone, guidance):
    module, ctx, text = _section(plugin, monkeypatch, guidance)
    *before, sentence = text.split("\n\n")
    assert before == [module.LCM_SYSTEM_PROMPT_NOTE, *([module.LCM_WHEN_TO_LOOK_NOTE] if guidance == "look" else [])]
    # The digest of the file that was measured (it ends in a newline). Another text needs another measurement.
    assert hashlib.sha256(f"{sentence}\n".encode()).hexdigest() == (
        "b7c00f1ed91d4a68001a652706c29ead69c740baf803ad51f3a073ec2c8966af")
    assert len(text) <= 4000  # Hermes refuses a longer section, and the note would go with it
    # Hermes asks again after each compaction. The answer stays: a running process keeps the store's zone.
    ctx.engine._ensure_storage()
    assert ctx.engine.tool_calendar().name == "Asia/Bangkok"
    host_zone("UTC")
    assert ctx.sections[0][1]({"session_id": "ordinary"}) == text
    ctx.engine.on_session_start("next", boundary_reason="compression", old_session_id="ordinary", platform="cli")
    assert ctx.sections[0][1]({"session_id": "next"}) == text


@pytest.mark.parametrize("guidance", ["v1", "look"])
@pytest.mark.parametrize("why", ["UTC", "older store", "lcm_recent off", "rollups off", "switch off",
                                 "switch on, UTC"])
def test_everywhere_else_the_section_stays_as_it_was(plugin, monkeypatch, tmp_path, host_zone, guidance, why):
    env = {"lcm_recent off": {"LCM_DISABLED_TOOLS": "lcm_recent"}, "rollups off": {"LCM_TEMPORAL_ROLLUPS_ENABLED": "false"},
           "switch off": {"LCM_LOCAL_DAYS": "false"}, "switch on, UTC": {"LCM_LOCAL_DAYS": "true"}}.get(why, {})
    if why == "UTC":
        host_zone("UTC")
    elif why == "older store":
        _older_store(tmp_path / "home")
    module, ctx, text = _section(plugin, monkeypatch, guidance, **env)
    expected = module.LCM_SYSTEM_PROMPT_NOTE + (f"\n\n{module.LCM_WHEN_TO_LOOK_NOTE}" if guidance == "look" else "")
    assert text == expected
    ctx.engine._ensure_storage()
    assert ctx.sections[0][1]({"session_id": "ordinary"}) == expected


def test_a_file_that_is_no_store_gets_no_section_as_before(plugin, tmp_path, host_zone):
    (tmp_path / "home").mkdir(exist_ok=True)
    (tmp_path / "home" / "lcm.db").write_bytes(b"not a database" * 100)
    ctx = plugin[1](SectionContext())
    with pytest.raises(sqlite3.DatabaseError):  # Hermes logs it and goes on without LCM-X
        ctx.engine.on_session_start("ordinary", platform="cli")
    assert ctx.sections[0][1]({"session_id": "ordinary"}) == ""


@pytest.mark.parametrize("older", [True, False])
def test_a_zone_that_cannot_be_read_leaves_the_section_as_it_was(plugin, monkeypatch, tmp_path, host_zone, older):
    if older:
        _older_store(tmp_path / "home")
    module, ctx, text = _section(plugin, monkeypatch, "v1")
    periods, reads = importlib.import_module(f"{module.__name__}.rollup_periods"), []

    def unreadable(connection):
        reads.append(connection)
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(periods, "stored_day_zone", unreadable)
    assert ctx.sections[0][1]({"session_id": "ordinary"}) == text and reads
    assert (text == module.LCM_SYSTEM_PROMPT_NOTE) is older


def test_the_switch_for_local_days_brings_the_sentence_to_an_older_store(plugin, monkeypatch, tmp_path):
    _older_store(tmp_path / "home")
    module, _, text = _section(plugin, monkeypatch, "v1", LCM_LOCAL_DAYS="true", LCM_SUMMARY_TIME_ZONE="Asia/Tokyo")
    assert text == f"{module.LCM_SYSTEM_PROMPT_NOTE}\n\n{module.LCM_ASK_THE_DAY_FIRST_NOTE}"


@pytest.mark.parametrize("why", ["error", "zone this machine does not know"])
def test_without_a_known_day_the_note_stays(plugin, monkeypatch, host_zone, why):
    module, ctx, text = _section(plugin, monkeypatch, "v1")
    assert text.endswith(module.LCM_ASK_THE_DAY_FIRST_NOTE)

    def calendar():
        if why == "error":
            raise RuntimeError("no calendar")
        periods = importlib.import_module(f"{module.__name__}.rollup_periods")
        return periods.RollupCalendar(enabled=True, noted="Mars/Base")  # as rollup_periods gives it: UTC days

    monkeypatch.setattr(ctx.engine, "tool_calendar", calendar)
    assert ctx.sections[0][1]({"session_id": "ordinary"}) == module.LCM_SYSTEM_PROMPT_NOTE


def test_a_session_lcm_leaves_alone_gets_no_day_sentence(plugin, monkeypatch, host_zone):
    _, ctx, text = _section(plugin, monkeypatch, "v1", "stateless", LCM_STATELESS_SESSION_PATTERNS="stateless")
    assert text == ""
    ctx.engine.on_session_start("ordinary", platform="cli")
    assert ctx.sections[0][1]({"session_id": "ordinary"}) != ""
