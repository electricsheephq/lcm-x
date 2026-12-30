"""#3806: a marked turn can share a hosted route, but never its new rows (I1, I2, I9, I14)."""

import threading
from types import SimpleNamespace

import pytest

from hermes_lcm import escalation, leaf_prep, tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from tests.test_787_slice1_background_leaf_prep import SUMMARY, WINDOW, _crossing_view, _turn_end, _view
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider
from tests.test_preparation_defaults import CLOUD, LOCAL


def _profile(home, main, compression):
    model = "".join(f"  {k}: {v}\n" for k, v in main.items())
    aux = "".join(f"    {k}: {v}\n" for k, v in compression.items())
    (home / "config.yaml").write_text(f"model:\n{model}auxiliary:\n  compression:\n{aux}")


@pytest.fixture
def chat(tmp_path, monkeypatch, _isolated, provider):
    engines = []

    def start(route=CLOUD, *, opt_in=False, compression=None, **settings):
        home = tmp_path / str(len(engines))
        home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(home))
        _profile(home, route, compression or {})
        if opt_in:
            monkeypatch.setenv("LCM_BACKGROUND_LEAF_PREP_ENABLED", "true")
        else:
            monkeypatch.delenv("LCM_BACKGROUND_LEAF_PREP_ENABLED", raising=False)
        config = LCMConfig.from_env()
        config.database_path = str(home / "lcm.db")
        config.__dict__.update(dict(leaf_chunk_tokens=2000, fresh_tail_count=2, embeddings_enabled=False,
                                    temporal_rollups_enabled=False, background_leaf_prep_max_calls=64) | settings)
        engine = LCMEngine(config=config, hermes_home=str(home))
        engines.append(engine)
        engine.on_session_start("S", platform="telegram", context_length=WINDOW, conversation_id="conv")
        return engine

    yield start
    for session in ("S", "other"):
        _isolated.mark_turn(session)
    assert _isolated.wait_idle(20)
    for engine in engines:
        engine.shutdown()


@pytest.mark.parametrize("session", ["S", "other"])
@pytest.mark.parametrize("opt_in", [False, True])
def test_hosted_worker_keeps_going_during_a_turn(chat, _isolated, provider, session, opt_in):
    engine = chat(opt_in=opt_in)
    view = _crossing_view(engine)
    _isolated.mark_turn(session, "busy", active=True)
    _turn_end(engine, view)
    assert provider.on("lcm-leaf-prep") >= 2
    result = engine.compress(view, current_tokens=tokens.count_messages_tokens(view))
    assert _isolated.counters["promoted"] and result[-1] == view[-1]


@pytest.mark.parametrize("route", [LOCAL, {}], ids=["local", "unknown"])
def test_a_waiting_job_cannot_hold_up_a_hosted_job(chat, _isolated, provider, route):
    local, hosted = chat(route, opt_in=True), chat()
    _isolated.mark_turn("other", "busy", active=True)
    _turn_end(local, _crossing_view(local))
    assert not provider.calls
    _turn_end(hosted, _crossing_view(hosted))
    assert leaf_prep.has_cached_leaf(hosted._store.db_path, "conv")
    assert not leaf_prep.has_cached_leaf(local._store.db_path, "conv")
    _isolated.mark_turn("other")
    assert _isolated.wait_idle(10) and leaf_prep.has_cached_leaf(local._store.db_path, "conv")


def test_a_queued_job_stops_before_the_new_turn_and_its_old_tail(chat, _isolated, provider):
    engine = chat(depth_target_ratio=0.1)
    view = _view(14)
    prompts = []
    provider.result = lambda prompt: prompts.append(prompt) or SUMMARY
    with leaf_prep.compress_in_flight(engine._config):
        _turn_end(engine, view, tokens_now=WINDOW)
        assert not provider.calls
        _isolated.mark_turn("S", "busy", active=True)
        engine.ingest(view + _view(80)[len(view):])
    assert _isolated.wait_idle(10)
    chain = leaf_prep.ready_chain(engine._store.db_path, "conv", 0)
    assert prompts and chain
    assert chain[-1].covered_end <= len(view) - 2
    assert all("[T13]" not in prompt and "[T14]" not in prompt for prompt in prompts)


@pytest.mark.parametrize("error", ["429 too many requests", "No credit remaining"])
def test_a_quota_stop_returns_to_idle_only_after_the_pause(chat, provider, _isolated, monkeypatch, error):
    now = SimpleNamespace(value=100.)
    for module in (leaf_prep, escalation):
        monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now.value))
    engine = chat()
    view = _crossing_view(engine)
    provider.result = RuntimeError(error)
    _isolated.mark_turn("other", "busy", active=True)
    _turn_end(engine, view)
    assert len(provider.calls) == 1
    provider.result = SUMMARY
    now.value += 1801
    _turn_end(engine, view)
    assert len(provider.calls) == 1
    _isolated.mark_turn("other")
    assert _isolated.wait_idle(10) and len(provider.calls) > 1


def test_a_long_hosted_turn_counts_towards_the_pause(chat, provider, _isolated, monkeypatch):
    now = SimpleNamespace(value=100.)
    monkeypatch.setattr(leaf_prep, "time", SimpleNamespace(monotonic=lambda: now.value))
    engine = chat()
    key = str(engine._store.db_path), "conv"
    _isolated.turn_ended(key)
    now.value += 10
    engine.note_turn_started()
    _isolated._passed_over(key)
    _isolated._passed_over(key)
    _isolated.mark_turn("S", "busy", active=True)
    now.value += 40
    _isolated.mark_turn("S")
    _turn_end(engine, _crossing_view(engine))
    assert provider.calls and key not in _isolated._overtaken


@pytest.mark.parametrize("how", ["undo", "retry"])
def test_withdrawn_messages_never_publish_the_inflight_answer(chat, provider, _isolated, how):
    engine = chat()
    view = _crossing_view(engine)[1:]
    started, release = threading.Event(), threading.Event()

    def slow(prompt):
        started.set()
        assert release.wait(15)
        return "Withdrawn work. " + SUMMARY

    provider.result = slow
    engine.ingest(view)
    engine.last_prompt_tokens = WINDOW
    engine._prepare_leaves_after_turn(view)
    try:
        assert started.wait(10)
        # Repeated /undo takes back the whole suffix, including a row of the first leaf.
        # LCM-X still has the old rows. /retry repeats the question with a different reply.
        replacement = [dict(view[0])] if how == "retry" else [{"role": "user", "content": "new question"}]
        replacement.append({"role": "assistant", "content": "different reply"})
        engine.ingest(replacement)
    finally:
        release.set()
    assert _isolated.wait_idle(15)
    provider.result = SUMMARY
    # Grow a new history to the trigger so a no-op on a short replacement cannot pass.
    replacement.extend(dict(m, content="new " + m["content"]) for m in view)
    result = engine.compress(replacement, current_tokens=tokens.count_messages_tokens(replacement))
    assert engine._dag.get_session_nodes("S")
    assert result and "Withdrawn work" not in str(result)
    assert all("Withdrawn work" not in node.summary for node in engine._dag.get_session_nodes("S"))
    assert not leaf_prep.has_cached_leaf(engine._store.db_path, "conv", 0)


HOSTED = {"provider": "openrouter", "model": "x/y"}


@pytest.mark.parametrize("switch", [False, True], ids=["profile", "model-switch"])
def test_local_main_fallback_waits_out_a_ten_minute_turn(chat, provider, _isolated, monkeypatch, switch):
    now = SimpleNamespace(value=100.)
    monkeypatch.setattr(leaf_prep, "time", SimpleNamespace(monotonic=lambda: now.value))
    engine = chat(CLOUD if switch else LOCAL, compression=HOSTED)
    if switch:
        engine.update_model("local-main", WINDOW, **LOCAL)
    assert engine._config.background_leaf_prep_enabled
    landed = []

    def fallback(prompt):
        # Hermes tries the main agent after the hosted provider refuses.
        route = getattr(escalation._summary_call, "route", None)
        if isinstance(route, dict):
            route.update(provider="custom", model="local-main", fallback_label="main-agent(custom)", failure="429")
        landed.append(bool(_isolated._turns))
        return SUMMARY

    provider.result = fallback
    _isolated.mark_turn("S", "busy", active=True)
    _turn_end(engine, _crossing_view(engine))
    now.value += 600
    assert _isolated.wait_idle(10) and not landed
    _isolated.mark_turn("S")
    assert _isolated.wait_idle(10) and len(landed) == 12 and not any(landed)


@pytest.mark.parametrize("change", [LOCAL, {"max_concurrency": 1}, None], ids=["local", "one-slot", "unreadable"])
@pytest.mark.parametrize("after", [0, 1], ids=["before-queue", "after-first-call"])
def test_live_edit_defers_the_next_call(chat, provider, _isolated, change, after):
    engine = chat(opt_in=True, compression=HOSTED)

    def edit():
        home = engine._store.db_path.parent
        if change:
            _profile(home, CLOUD, HOSTED | change)
        else:
            (home / "config.yaml").write_text("model: [")

    if after:
        provider.hook = edit
    else:
        edit()
    _isolated.mark_turn("S", "busy", active=True)
    _turn_end(engine, _crossing_view(engine))
    assert len(provider.calls) == after
    _isolated.mark_turn("S")
    assert _isolated.wait_idle(10) and len(provider.calls) > after


def test_equal_hosted_turns_do_not_release_the_pause(chat, provider, _isolated, monkeypatch):
    now = SimpleNamespace(value=100.)
    monkeypatch.setattr(leaf_prep, "time", SimpleNamespace(monotonic=lambda: now.value))
    engine = chat()
    key = str(engine._store.db_path), "conv"
    view = _crossing_view(engine)
    _isolated.turn_ended(key)
    for elapsed, should_prepare in ((80, True), (80, True), (80, False), (119, False), (120, True)):
        now.value += 20
        engine.note_turn_started()
        now.value += elapsed - 20
        _isolated.ready_chain(*key, 99999)
        before = len(provider.calls)
        _turn_end(engine, view)
        assert (len(provider.calls) > before) == should_prepare


def test_refusal_follows_summary_route_across_model_switch(chat, provider, _isolated, monkeypatch):
    now = SimpleNamespace(value=100.)
    for module in (leaf_prep, escalation):
        monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now.value))
    engine = chat(compression=HOSTED)
    view = _crossing_view(engine)
    provider.result = RuntimeError("429 too many requests")
    _isolated.mark_turn("other", "busy", active=True)
    _turn_end(engine, view)
    assert len(provider.calls) == 1
    provider.result = SUMMARY
    now.value += 1801
    engine.update_model("other", WINDOW, provider="anthropic")
    _turn_end(engine, view)
    assert len(provider.calls) == 1
    _isolated.mark_turn("other")
    assert _isolated.wait_idle(10) and len(provider.calls) > 1


def test_refusal_of_inherited_model_does_not_follow_a_different_model(chat, provider, _isolated, monkeypatch):
    now = SimpleNamespace(value=100.)
    for module in (leaf_prep, escalation):
        monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now.value))
    engine = chat(dict(CLOUD, default="first"))
    engine.update_model("first", WINDOW, **CLOUD)
    view = _crossing_view(engine)
    provider.result = RuntimeError("429 too many requests")
    _isolated.mark_turn("other", "busy", active=True)
    _turn_end(engine, view)
    assert len(provider.calls) == 1
    provider.result = SUMMARY
    now.value += 1801
    engine.update_model("second", WINDOW, **CLOUD)
    _turn_end(engine, view)
    assert len(provider.calls) > 1


def test_a_profile_with_preparation_off_still_has_foreground_priority(chat, provider, _isolated):
    hosted, other = chat(), chat(LOCAL)
    assert not other._config.background_leaf_prep_enabled
    with leaf_prep.compress_in_flight(other._config):
        _turn_end(hosted, _crossing_view(hosted))
        assert not provider.calls
    assert _isolated.wait_idle(10) and provider.calls


@pytest.mark.parametrize("limit", ["true", "${UNSET_TEST_COMPRESSION_SLOTS}"])
def test_a_possible_single_slot_keeps_preparation_off(chat, limit, monkeypatch):
    monkeypatch.delenv("UNSET_TEST_COMPRESSION_SLOTS", raising=False)
    engine = chat(compression={"max_concurrency": limit})
    assert not engine._config.background_leaf_prep_enabled
