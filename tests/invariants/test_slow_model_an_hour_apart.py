"""A slow summary model and an hour between the messages: every message meets a new engine.

Hermes lets the agent of an idle chat go after an hour (gateway/run.py). The new engine took a call to need 30 seconds,
so a merge went first with 85 seconds and was cut, the route counted as silent, and no leaf was asked for: in every
pass, because the next engine did not know it either. The provider here only moves a fake clock.
"""

import copy
from pathlib import Path

import pytest

import hermes_lcm.escalation as escalation
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from tests.invariants.test_issue_3450_merge_and_leaf_take_turns import (  # noqa: F401 (fixtures)
    SUMMARY, _grow_past_target, _kinds, chat, clock)

HOUR = 3700.0


def _process_restart():
    getattr(escalation, "_kept_estimates", {}).clear()


@pytest.fixture
def idle_chat(chat, clock, request):  # noqa: F811
    """A chat whose old summaries need a merge, and ``next_message``: a new engine after an hour, then one pass."""
    def make(merge=100.0, leaf=60.0, **settings):
        c = chat(leaf, **settings)
        _grow_past_target(c)
        c.answer = lambda is_merge: (SUMMARY, merge if is_merge else leaf)
        home = c.engine._hermes_home

        def new_engine(session="S", conversation="conv", **changed):
            clock.offset += HOUR
            vars(c.engine._config).update(changed)
            engine = LCMEngine(config=LCMConfig(**{
                name: value for name, value in vars(c.engine._config).items() if name in LCMConfig.__dataclass_fields__}),
                hermes_home=home)
            request.addfinalizer(engine.shutdown)
            engine.on_session_start(session, context_length=200_000, conversation_id=conversation)
            c.engine = engine
            return engine

        def next_message(**changed):
            new_engine(**changed)
            c.write(3)
            return [(kind, end) for kind, end, _timeout in c.compact()]

        c.new_engine, c.next_message = new_engine, next_message
        _process_restart()
        return c
    return make


def test_a_new_engine_after_an_hour_knows_the_pace(idle_chat):
    """On the base each of these passes is one merge that is cut."""
    c = idle_chat()
    seen = [c.next_message() for _ in range(12)]
    assert seen[0] == [("merge", "cut")]  # nobody knows the model yet
    assert all(any(end == "ok" for _kind, end in calls) for calls in seen[1:]), seen
    kinds = [kind for calls in seen for kind, end in calls if end == "ok"]
    assert kinds.count("leaf") >= 6 and kinds.count("merge") >= 3, seen


def test_a_restart_of_the_process_costs_one_pass(idle_chat):
    c = idle_chat()
    for _ in range(3):
        c.next_message()
    _process_restart()
    seen = [c.next_message() for _ in range(6)]
    assert seen[0] == [("merge", "cut")], seen
    assert all(any(end == "ok" for _kind, end in calls) for calls in seen[1:]), seen


def test_another_chat_of_the_store_is_not_steered_by_it(idle_chat):
    """The new summaries of one chat may take much longer than those of another one."""
    c = idle_chat()
    for _ in range(3):
        c.next_message()
    known = c.engine._foreground_estimates
    other = c.new_engine(session="T", conversation="another")
    assert other._new_foreground_budget().estimates is not known and not other._foreground_estimates.calls
    assert c.new_engine()._new_foreground_budget().estimates is known and known.calls


def test_an_engine_that_goes_on_with_another_chat_keeps_what_it_knows_and_the_chats_part(idle_chat):
    """The other chat starts with the engine's numbers, as before. From then on each has its own, also in new engines."""
    c = idle_chat()
    for _ in range(3):
        c.next_message()
    first, e = c.engine._foreground_estimates, c.engine
    first.merges_waiting, first.leaf_seconds_per_token = {"conv": 2}, {"": [0.1]}
    first.record_finalize(1.0)
    before = copy.deepcopy(vars(first))
    e.on_session_start("T", context_length=200_000, conversation_id="another")
    second = e._new_foreground_budget().estimates
    assert e._hold_conversation_key() == "another" and second is not first and vars(second) == before
    second.record_call("", 1.0)
    second.record_finalize(9.0)
    second.merges_waiting["conv"], second.merge_wall = 5, 7.0
    second.leaf_seconds_per_token[""].append(9.0)
    assert vars(first) == before
    assert c.new_engine()._new_foreground_budget().estimates is first and vars(first) == before
    assert c.new_engine(session="T", conversation="another")._new_foreground_budget().estimates is second
    after = copy.deepcopy(vars(second))
    first.record_call("", 90.0)
    assert vars(second) == after != before


def _home(engine):
    home = Path(engine._hermes_home)
    home.mkdir(parents=True, exist_ok=True)
    return home / "config.yaml"


OTHERS = {
    "summary model": lambda e: setattr(e._config, "summary_model", "quick"),
    "fallback model": lambda e: setattr(e._config, "summary_fallback_models", ["quick"]),
    "reasoning effort": lambda e: setattr(e._config, "summary_reasoning_effort", "low"),
    "the chat's model": lambda e: e.update_model("quick", 200_000, provider="p", base_url="http://one"),
    "the chat's provider": lambda e: e.update_model("", 200_000, provider="quick"),
    "the chat's server": lambda e: e.update_model("", 200_000, base_url="http://quick"),
    "Hermes' summary provider": lambda e: _home(e).write_text("auxiliary:\n  compression:\n    provider: quick\n"),
    "Hermes' summary model": lambda e: _home(e).write_text("auxiliary:\n  compression:\n    model: quick\n"),
    "Hermes' summary server": lambda e: _home(e).write_text("auxiliary:\n  compression:\n    base_url: http://quick\n"),
    "Hermes' reasoning effort": lambda e: _home(e).write_text("auxiliary:\n  compression:\n    reasoning_effort: low\n"),
    "Hermes' request options": lambda e: _home(e).write_text("auxiliary:\n  compression:\n    extra_body:\n      think: false\n"),
}


@pytest.mark.parametrize("change", OTHERS)
def test_a_quick_model_never_starts_with_a_slow_ones_pace(idle_chat, change):
    c = idle_chat()
    for _ in range(3):
        c.next_message()
    slow = c.engine._foreground_estimates
    assert max(slow.calls[""]) >= 60 and slow.merge_wall
    engine = c.new_engine()
    OTHERS[change](engine)
    c.answer = lambda is_merge: (SUMMARY, 20.0)
    c.write(3)
    kinds = _kinds(c.compact())
    assert kinds[0] == "merge" and kinds[-1] == "leaf", kinds  # both in one pass, and the merge first
    quick = engine._foreground_estimates
    assert quick is not slow and set(sum(quick.calls.values(), [])) == {20.0} and not quick.merges_waiting
    assert 20.0 not in sum(slow.calls.values(), [])


def test_a_model_that_changes_under_a_running_engine_gets_its_own_pace_and_the_old_one_comes_back(idle_chat):
    c = idle_chat()
    for _ in range(3):
        c.next_message()
    e = c.engine
    slow = e._foreground_estimates
    e.update_model("quick", 200_000)
    assert e._new_foreground_budget().estimates is not slow and not e._foreground_estimates.calls
    e.update_model("", 200_000)
    assert e._new_foreground_budget().estimates is slow


@pytest.mark.parametrize("text", ["auxiliary: 7\n", "auxiliary:\n  compression: [a]\n", "- a\n", "a: [\n", None])
def test_an_odd_config_file_of_hermes_stops_nothing(idle_chat, text):
    c = idle_chat()
    _home(c.engine).write_text(text) if text else _home(c.engine).mkdir()
    seen = [c.next_message() for _ in range(3)]
    assert all(any(end == "ok" for _kind, end in calls) for calls in seen[1:]), seen


def test_two_profiles_do_not_share(idle_chat, tmp_path, request):
    c = idle_chat()
    for _ in range(3):
        c.next_message()
    slow = c.engine._foreground_estimates
    for name, path in (("profile", str(tmp_path / "other" / "lcm.db")), ("memory", ":memory:"), ("memory", ":memory:")):
        (tmp_path / "other").mkdir(exist_ok=True)
        engine = LCMEngine(config=LCMConfig(database_path=path, embeddings_enabled=False), hermes_home=str(tmp_path / name))
        request.addfinalizer(engine.shutdown)
        engine.on_session_start("S", context_length=200_000, conversation_id="conv")  # the same chat by name
        own = engine._new_foreground_budget().estimates
        assert own is not slow and not own.calls
        own.record_call("", 90.0)  # the second store in memory is another store than the first


@pytest.mark.parametrize("seconds", [10.0, 20.0, 28.0])
def test_a_quick_model_does_the_same_with_new_engines_as_with_one(idle_chat, seconds):
    """Whole groups first, then the leaf, nothing cut and no turns."""
    c = idle_chat(merge=seconds, leaf=seconds)
    seen = [c.next_message() for _ in range(6)]
    assert all(end == "ok" for calls in seen for _kind, end in calls) and all(("leaf", "ok") in calls for calls in seen), seen
    assert not c.engine._foreground_estimates.merges_waiting


def test_a_quick_model_that_was_silent_once_goes_on_with_a_leaf_in_every_pass(idle_chat):
    """Its long wait is remembered for eight calls: merge and leaf may take turns so long, but no pass is lost."""
    c = idle_chat(merge=20.0, leaf=20.0)
    c.next_message()
    c.answer = lambda is_merge: (SUMMARY, 10_000.0)
    c.next_message()
    c.answer = lambda is_merge: (SUMMARY, 20.0)
    seen = [c.next_message() for _ in range(12)]
    assert all(calls and all(end == "ok" for _kind, end in calls) for calls in seen), seen
    assert set(c.engine._foreground_estimates.calls[""]) == {20.0}, c.engine._foreground_estimates.calls


def test_what_is_kept_has_a_limit_and_a_chat_in_use_stays():
    new, kept = escalation.ForegroundEstimates, escalation._kept_estimates
    used = escalation.kept_estimates("used", ("route",), new())
    for n in range(escalation._ESTIMATES_KEPT + 20):
        escalation.kept_estimates(f"chat {n}", ("route",), new())
        assert escalation.kept_estimates("used", ("route",), new()) is used
    assert len(kept) == escalation._ESTIMATES_KEPT and ("chat 0", ("route",)) not in kept
    used.record_call("", 90.0)
    kept.clear()  # an engine whose entry had to go keeps its numbers
    assert vars(escalation.kept_estimates("used", ("route",), used)) == vars(used)
