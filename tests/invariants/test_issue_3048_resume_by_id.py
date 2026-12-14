"""#3048/#3006: a committed leaf survives an interrupted host-list swap."""
import logging
import sqlite3
import time
from collections import Counter
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace

import pytest

from hermes_lcm import escalation, externalize, host_uid_emit, leaf_prep
from hermes_lcm import engine as engine_module
from hermes_lcm.dag import SummaryNode
from hermes_lcm.emission_projection import _emission_identity
from hermes_lcm.externalize import is_externalized_placeholder
from hermes_lcm.host_uid import _UID_RECOGNITION
from hermes_lcm.lifecycle_state import LifecyclePublicationConflictError
from hermes_lcm.message_analysis import _merge_adjacent_assistant_messages
from hermes_lcm.summary_prefix import _summary_part_text
from hermes_lcm.tokens import count_messages_tokens
from tests import test_issue_1162_escape_v0291 as reorder
from tests.invariants import test_issue_2819_escape_memo_eviction as escape
from tests.invariants.test_issue_2819_escape_memo_eviction import lines as lines
from tests.invariants.test_issue_2819_trimmed_store import _trim_like_older_build
from tests.invariants.test_issue_2815_uid_restart import _open, _view
from tests.test_host_uid_shadow import _bindings, _counts, _rows, _state_db
from tests.test_issue_581_582_store_complete_survival import _stage, summaries as summaries
from tests.test_issue_671_stub_first_exit import THRESHOLD as STUB_THRESHOLD
from tests.test_issue_671_stub_first_exit import tool_view

PIXELS = [{"type": "text", "text": "settings screenshot"},
          {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
GATEWAY_TEXT = "settings screenshot\n[screenshot]"


def visible_nodes(engine, view):
    nodes = []
    for row in view:
        text = row.get("content")
        if row["role"] in ("user", "assistant") and isinstance(text, str):
            if text.startswith(engine_module._PRESERVED_OBJECTIVE_CONTEXT_PREFIX + "\n"):
                until, parts = 0, ()
                for header in engine._LCM_SUMMARY_PART_HEADER_RE.finditer(text):
                    if header.start() >= until and text[:header.start()].endswith("\n\n---\n\n"):
                        length, found = engine._verified_lcm_summary_prefix(text[header.start():])
                        until, parts = (header.start() + length, found) if found else (until, parts)
                nodes.extend(parts)  # the last run: the kept request can quote an earlier one
                continue
            nodes.extend(engine._verified_lcm_summary_prefix(text)[1])
    return nodes


def _sources(engine, nodes):
    return {sid for node in nodes for sid in engine._dag.source_message_ids(node, limit=2**63 - 1)}


def out_of_view(engine, view):
    """Stored rows that stand neither in the list nor under a summary that the list shows.
    One message in the list stands for one stored row: first by identity, then as a part of a longer text."""
    shown = _sources(engine, visible_nodes(engine, view))
    stored = [row for row in engine._store.get_session_messages(engine._session_id) if row["store_id"] not in shown]
    present = Counter(engine._message_replay_identity(row, strip_carrier=False) for row in view)
    spare = present - Counter(engine._message_replay_identity(row, stored_row=True) for row in stored)
    texts = []
    for row in view:
        identity = engine._message_replay_identity(row, strip_carrier=False)
        if spare[identity] and isinstance(row.get("content"), str):
            spare[identity] -= 1
            texts.append(row["content"])
    stubs = {row.get("tool_call_id") for row in view if row["role"] == "tool"
             and isinstance(row.get("content"), str) and is_externalized_placeholder(row["content"])}
    missing = []
    for row in sorted(stored, key=lambda row: -len(str(row["content"]))):  # a short text must not take a longer one's place
        identity = engine._message_replay_identity(row, stored_row=True)
        if present[identity]:
            present[identity] -= 1
        elif identity[0] == "tool" and row.get("tool_call_id") in stubs:
            stubs.remove(row.get("tool_call_id"))
        elif (row["role"] in ("user", "assistant") and isinstance(text := row["content"], str)
              and (proof := engine._verified_lcm_summary_prefix(text))[0] == len(text)
              and (sources := _sources(engine, proof[1])) and sources <= shown):
            continue
        elif row["role"] in ("user", "assistant") and (text := row["content"]) and (
                at := next((i for i, longer in enumerate(texts) if text in longer), None)) is not None:
            texts[at] = texts[at].replace(text, "\0", 1)
        else:
            missing.append(row["store_id"])
    return sorted(missing)


def assert_visible(engine, view):
    missing = out_of_view(engine, view)
    assert not missing, (missing, visible_nodes(engine, view), [str(row.get("content"))[:75] for row in view])


def _compress(engine, view, *, current_tokens=None, **kwargs):
    return engine.compress(deepcopy(view), current_tokens=current_tokens or count_messages_tokens(view), **kwargs)


def _interrupt(engine, view, kind, *, lose="refused", small=False):
    index = next(i for i, row in enumerate(view) if row["role"] == "tool")
    if kind == "screenshot":
        view[index]["content"] = deepcopy(PIXELS)
    if kind == "merged":
        reply = view[index + 1]
        view.insert(index + 2, dict(reply, content="Additional plain reply",
                                   message_uid="extra-reply", timestamp=reply["timestamp"] + 1))
    if not small:
        view[-11]["content"] += " data" * 6500
    engine.ingest(deepcopy(view[:-1]))
    published = _compress(engine, view, force=True)
    leaves = engine._dag.get_session_nodes(engine._session_id)
    assert leaves and visible_nodes(engine, published), engine._last_compression_noop_reason
    old = deepcopy(view)
    if kind in ("screenshot", "text"):
        old[index]["content"] = GATEWAY_TEXT if kind == "screenshot" else "host changed this result"
    elif kind == "merged":
        old[index + 1:index + 3] = _merge_adjacent_assistant_messages(old[index + 1:index + 3])
        assert old[index + 1]["_absorbed_message_uids"] == ["extra-reply"]
    if lose == "refused":
        engine.record_rejected_compaction()
        engine.note_turn_complete()
    return old, leaves[-1].node_id, published


SETTINGS = dict(fresh_tail_count=2, leaf_chunk_tokens=3000, survival_fit=False, embeddings_enabled=False,
                temporal_rollups_enabled=False, dynamic_leaf_chunk_enabled=False,
                large_output_externalization_threshold_chars=1_000_000)
THRESHOLD = 20_000


def _reopen(path, session="S", **overrides):
    engine = _open(path, session=session, **(SETTINGS | overrides))
    engine.threshold_tokens = THRESHOLD
    return engine


@pytest.fixture
def scenario(tmp_path, monkeypatch, summaries):
    monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)

    def summarize(**kwargs):
        source = kwargs["text"]
        summaries.append(source)
        digest = sha256(source.encode()).hexdigest()[:12]
        return f"Earlier turns {digest}.\nExpand for details about: turns", 1

    monkeypatch.setattr(engine_module, "summarize_with_escalation", summarize)
    monkeypatch.setattr(externalize, "time", SimpleNamespace(
        time=lambda: 1_000, time_ns=lambda: 1_000_000_000_000,
        gmtime=lambda: time.gmtime(1_000), strftime=time.strftime,
    ))
    _state_db(tmp_path, [("S", None, "compression"), ("child", "S", None),
                         ("fork", "S", None, "cli", '{"_branched_from":"S"}')])

    def start(arm, session="S", **overrides):
        path = tmp_path / arm
        path.mkdir()
        (path / "state.db").symlink_to(tmp_path / "state.db")
        return path, _reopen(path, session, **overrides)

    return start


@pytest.mark.parametrize("lose", ["stopped", "refused"])
@pytest.mark.parametrize("mode,later,kind,small,background", [
    (mode, later, kind, small, False) for mode in ("shadow", "on") for later, kind, small in (
        [(later, kind, False) for later in (False, True) for kind in ("screenshot", "text", "merged", "exact")]
        + [(False, "screenshot", True)]
    )
] + [("shadow", True, "screenshot", False, True)])
def test_first_retry(scenario, monkeypatch, caplog, lose, mode, later, kind, small, background):
    caplog.set_level(logging.DEBUG, logger="hermes_lcm.compaction")
    caplog.set_level(logging.DEBUG, logger="hermes_lcm.store_complete")
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    settings = dict(background_leaf_prep_enabled=background, background_merge_prep_enabled=background,
                    threshold_full_sweep_enabled=background)
    if background:
        monkeypatch.setattr(escalation, "_invoke_summary_llm",
                            lambda *args, **kwargs: "Earlier turns.\nExpand for details about: turns")
    outcomes, progress = {}, {}
    for arm in ("base", "repair", "control"):
        path, engine = scenario(arm, **settings)
        with monkeypatch.context() as patch:
            if arm == "base":
                patch.setattr(type(engine), "_interrupted_commit", lambda *_: False, raising=False)
            try:
                view = _view(11)[:-3]
                if later:
                    engine._config.leaf_chunk_tokens = 700
                    engine.ingest(deepcopy(view[:16]))
                    first = _compress(engine, view[:17], force=True)
                    assert visible_nodes(engine, first)
                    view = first + view[17:]
                    engine.note_turn_complete()
                    engine._config.leaf_chunk_tokens = SETTINGS["leaf_chunk_tokens"]
                old, node, published = _interrupt(
                    engine, view, kind, lose="stopped" if arm == "control" else lose, small=small,
                )
                if lose == "stopped" and arm != "control":
                    engine.shutdown()
                    engine = _reopen(path, **settings)
                if background:
                    engine.last_prompt_tokens = THRESHOLD - 1
                    engine._prepare_leaves_after_turn(published if arm == "control" else old)
                    assert leaf_prep._LEAF_PREP.wait_idle(3)
                if arm == "repair" and kind != "exact":
                    interrupted = _check(engine, old)
                    assert interrupted or kind == "merged"
                    eligible = _eligible_uids(engine, old)
                output = published if arm == "control" else _retry(engine, old)
                outcomes[arm] = output, _rows(engine), _bindings(engine), _counts(engine)
                if arm == "repair":
                    ids = visible_nodes(engine, output)
                    shown = _sources(engine, ids)
                    changed = GATEWAY_TEXT if kind == "screenshot" else "host changed this result"
                    changed_covered = any(sid in shown and role == "tool" and text == changed
                                          for sid, role, text, *_ in outcomes[arm][1])
                if arm != "base":
                    assert_visible(engine, output)
                    engine.note_turn_complete()
                    before = len(engine._dag.get_session_nodes("S"))
                    extension = _view(17)
                    for i in range(44, 68, 4):
                        output = [*output, *extension[i:i + 4]]
                        engine.ingest(deepcopy(output))
                        output = _compress(engine, output, force=True)
                        assert_visible(engine, output)
                        engine.note_turn_complete()
                    progress[arm] = len(engine._dag.get_session_nodes("S")) - before
            finally:
                engine.shutdown()
    base, repair = outcomes["base"], outcomes["repair"]
    assert repair[1] == base[1]
    assert count_messages_tokens(repair[0]) <= count_messages_tokens(base[0])
    assert progress["control"] > 0
    assert progress["repair"] >= progress["control"] - 1
    if kind == "exact" or (kind == "merged" and not interrupted):
        assert repair == base
    else:
        assert Counter(ids)[node] == 1
        assert len(repair[0]) < len(old)
        assert eligible
        assert eligible.isdisjoint(row.get("message_uid") for row in repair[0])
        if repair[2:] != base[2:]:
            print(f"bindings/counters differ in {mode}/{lose}/{later}/{kind}/{small}/{background}")
        if kind in ("text", "screenshot"):
            changed = GATEWAY_TEXT if kind == "screenshot" else "host changed this result"
            if mode == "on" and kind == "screenshot":
                # #2910: with ids on, Hermes' saved text of the screenshot is the stored row itself. No copy of it is
                # stored, and the stored screenshot is covered by the summary shown.
                assert not any(text == changed for _sid, _role, text, *_ in repair[1])
                assert any(sid in shown and role == "tool" and "settings screenshot" in str(text)
                           for sid, role, text, *_ in repair[1])
            else:
                assert any(row["content"] == changed for row in repair[0]) or changed_covered

def _retry(engine, old):
    return _compress(engine, old, current_tokens=THRESHOLD + 1)


@pytest.mark.parametrize("save", [False, True], ids=["refuses-growth", "saves-double-list"])
def test_already_stuck(scenario, monkeypatch, save):
    _, engine = scenario("stuck")
    try:
        old, node, published = _interrupt(engine, _view(11)[:-3], "screenshot")
        if save:  # an older version returned the summary with all its messages, and the host saved that list
            old = [row for row in published if visible_nodes(engine, [row])] + old
        with monkeypatch.context() as patch:
            patch.setattr(type(engine), "_interrupted_commit", lambda *_: False, raising=False)
            for _ in range(0 if save else 4):
                _retry(engine, old)
                engine.record_rejected_compaction()
                engine.note_turn_complete()
        # The host can request another compaction once its refusal cooldown ends.
        engine._no_progress_hold = None
        if save:
            assert node in visible_nodes(engine, old) and _eligible_uids(engine, old)
        result = _retry(engine, old)
        assert Counter(visible_nodes(engine, result))[node] == 1
        assert len(result) < len(old)
        assert_visible(engine, result)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("case", ["check-error", "no-ids", "only-new-ids", "off", "all-changed", "recent-tail",
                                  "ignore-pattern", "forced-overflow"])
def test_legacy_exit(scenario, monkeypatch, case):
    outcomes = {}
    for arm in ("base", "repair"):
        _, engine = scenario(arm)
        try:
            old, node, _ = _interrupt(engine, _view(11)[:-3], "screenshot")
            limit = engine._dag.get_node(node).source_ids[-1]
            if case in ("no-ids", "only-new-ids"):
                for row in old[:None if case == "no-ids" else limit]:
                    row.pop("message_uid", None)
            if case == "all-changed":
                for m in old[:limit]:
                    m["content"] = "changed " + str(m["content"])
            if case == "recent-tail":
                engine._config.fresh_tail_count = 100
            if case == "ignore-pattern":
                engine._config.ignore_message_patterns = ["unmatched synthetic pattern"]
            if case == "forced-overflow":
                engine._config.max_assembly_tokens = THRESHOLD
            with monkeypatch.context() as patch:
                if case == "off":
                    patch.setenv("LCM_HOST_MESSAGE_UID", "off")
                if arm == "base":
                    patch.setattr(type(engine), "_interrupted_commit", lambda *_: False, raising=False)
                elif case == "check-error":
                    frontier = engine._summary_frontier_nodes

                    def once():
                        patch.setattr(engine, "_summary_frontier_nodes", frontier)
                        raise sqlite3.OperationalError("synthetic read failure")

                    patch.setattr(engine, "_summary_frontier_nodes", once)
                outcomes[arm] = _retry(engine, old), _rows(engine), _counts(engine)
            if arm == "repair" and case == "recent-tail":
                engine.note_turn_complete()
                grown = [*old, *_view(40)[44:]]
                assert _check(engine, grown)
                recovered = _retry(engine, grown)
                assert Counter(visible_nodes(engine, recovered))[node] == 1
                assert_visible(engine, recovered)
        finally:
            engine.shutdown()
    assert outcomes["repair"] == outcomes["base"]


def test_visibility_control(scenario):
    _, engine = scenario("visibility")
    try:
        old = _view(4)
        engine.ingest(deepcopy(old))
        assert_visible(engine, old)
        with pytest.raises(AssertionError):
            assert_visible(engine, old[:-1])
        changed = dict(old[-1], content="Changed text that the store never saw")
        with pytest.raises(AssertionError):
            assert_visible(engine, [*old[:-1], changed])
        ids = [row[0] for row in _rows(engine)]
        _stage(engine, 0, ids[:4])
        copy = {"role": "user", "content": _summary_part_text(engine._dag.get_node(1))}
        copied_id = engine._store.append("S", copy, conversation_id="conv")
        # Raw sources alone do not account for a missing copy of the summary.
        with pytest.raises(AssertionError, match=rf"\(\[\s*{copied_id}\]"):
            assert_visible(engine, old)
        assert_visible(engine, [copy, *old[4:]])
    finally:
        engine.shutdown()


def test_resume_scope_and_ingest(scenario, monkeypatch):
    _, engine = scenario("scope")
    try:
        old, _, _ = _interrupt(engine, _view(11)[:-3], "screenshot")
        ingest = engine._ingest_messages
        observed = []

        def capture(*args, **kwargs):
            observed.append((engine._uid_resuming(), engine._uid_recognition_enabled()))
            return ingest(*args, **kwargs)

        monkeypatch.setattr(engine, "_ingest_messages", capture)
        recovered = _retry(engine, old)
        assert observed == [(True, False)]
        assert not engine._uid_resuming()
        assert not engine._uid_recognition_enabled()
        engine.note_turn_complete()
        _compress(engine, recovered)
        assert observed[-1] == (False, False)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("depth", [False, True], ids=["no-depth", "depth"])
@pytest.mark.parametrize("failure", ["route-closed", "first-call-raises", "publication-locked",
                                    "proof-refuses", "proof-raises"])
def test_fault_fallback(scenario, monkeypatch, summaries, failure, depth):
    outcomes, seen = {}, Counter()
    for arm in ("base", "repair"):
        _, engine = scenario(arm, threshold_full_sweep_enabled=True, leaf_chunk_tokens=1000, survival_fit=True,
                             fresh_tail_pressure_yield_enabled=False, large_output_externalization_enabled=True,
                             large_output_active_replay_stubbing_enabled=True,
                             depth_target_ratio=120 / 200_000 if depth else 0)
        try:
            engine.threshold_tokens = STUB_THRESHOLD
            old = tool_view(prefix=({"role": "user", "content": "earlier ask"},
                                    {"role": "assistant", "content": "earlier answer"}))[1:]
            for i, row in enumerate(old):
                row.update(message_uid=f"tool-view-{i}", timestamp=1_000.0 + i)
            engine.ingest(deepcopy(old))
            covered = [sid for sid, _, text, *_ in _rows(engine) if text in {"earlier ask", "earlier answer"}]
            _stage(engine, 0, covered)
            node = engine._dag.get_session_nodes("S")[0].node_id
            old[0]["content"] += " edited by the host"
            assert _check(engine, old)
            calls_before = len(summaries)
            with monkeypatch.context() as patch:
                if arm == "base":
                    patch.setattr(type(engine), "_interrupted_commit", lambda *_: False, raising=False)
                if failure == "route-closed":
                    patch.setattr(engine, "_summary_route_available", lambda: False)
                    outcome = _compress(engine, old)
                elif failure in {"proof-refuses", "proof-raises"}:
                    def fail_proof(result):
                        seen[arm] += 1
                        if failure == "proof-raises":
                            raise RuntimeError("synthetic failure of the proof")
                        return list(result)

                    patch.setattr(engine, "_summary_route_available", lambda: False)
                    if arm == "repair":
                        patch.setattr(engine, "_guard_uid_covered_drop", fail_proof)
                    outcome = _compress(engine, old)
                else:
                    summarize_leaf = engine._summarize_leaf_chunk_with_rescue

                    def fail_call(*args, **kwargs):
                        if seen[arm]:
                            return summarize_leaf(*args, **kwargs)
                        summaries.append("first leaf attempt")
                        seen[arm] += 1
                        raise RuntimeError("synthetic first summary call failure")

                    def locked(*args, **kwargs):
                        seen[arm] += 1
                        raise sqlite3.OperationalError("database is locked")

                    if failure == "first-call-raises":
                        patch.setattr(engine, "_summarize_leaf_chunk_with_rescue", fail_call)
                    else:
                        patch.setattr(engine, "_publish_leaf_node", locked)
                    outcome = _compress(engine, old)
                outcomes[arm] = outcome, _rows(engine), len(summaries) - calls_before
            if arm == "repair":
                # Check the result before the next successful pass changes summary coverage.
                visibility_failure = None
                try:
                    assert_visible(engine, outcome)
                except AssertionError as exc:
                    visibility_failure = exc
                engine.note_turn_complete()
                next_output = _compress(engine, old)
                recovered_nodes = visible_nodes(engine, next_output)
        finally:
            engine.shutdown()
    base, repair = outcomes.values()
    sizes = [f"{len(rows)} / {count_messages_tokens(rows)}" for rows, _, _ in (base, repair)]
    print(f"| {failure} / {'depth' if depth else 'no depth'} | {sizes[0]} | {sizes[1]} | {base[2]} / {repair[2]} |")
    assert repair[1] == base[1]
    assert count_messages_tokens(repair[0]) <= count_messages_tokens(base[0])
    assert visibility_failure is None, visibility_failure
    assert recovered_nodes.count(node) == 1
    if failure == "route-closed":
        assert all(row.get("content") != "earlier answer" for row in repair[0])
    else:
        assert seen["repair"] > 0
        assert repair[0] == base[0]


def test_eight_refusals(scenario, monkeypatch, summaries):
    passes, counts = {}, {}
    for arm in ("base", "repair"):
        _, engine = scenario(arm)
        try:
            old, node, _ = _interrupt(engine, _view(11)[:-3], "screenshot")
            engine.ingest(deepcopy(old))
            stored, eligible = _rows(engine), _eligible_uids(engine, old)
            assert eligible
            start = len(summaries)
            outputs, repairs = [], []
            with monkeypatch.context() as patch:
                if arm == "base":
                    patch.setattr(engine, "_interrupted_commit", lambda *_: False)
                for i in range(8):
                    if arm == "repair":
                        assert _check(engine, old) == eligible
                    result = _retry(engine, old)
                    outputs.append(result)
                    if eligible.isdisjoint(row.get("message_uid") for row in result):
                        assert Counter(visible_nodes(engine, result))[node] == 1
                        assert_visible(engine, result)
                        assert engine._last_compression_status == "compacted"
                        repairs.append(i)
                    assert _rows(engine) == stored
                    engine.record_rejected_compaction()
                    engine.note_turn_complete()
                    engine._no_progress_hold = None
            counts[arm] = repairs, len(summaries) - start
            passes[arm] = outputs
            if arm == "repair":
                accepted = outputs[0]
                assert not _check(engine, accepted)
                _compress(engine, accepted)
                engine.note_turn_complete()
                old, node, _ = _interrupt(engine, [*accepted, *_view(24)[44:]], "text", lose="stopped")
                eligible = _eligible_uids(engine, old)
                assert eligible and _check(engine, old)
                recovered = _retry(engine, old)
                assert eligible.isdisjoint(row.get("message_uid") for row in recovered)
                assert Counter(visible_nodes(engine, recovered))[node] == 1
                assert_visible(engine, recovered)
        finally:
            engine.shutdown()
    print(f"eight refusals (resume indices, summary calls): {counts}")
    assert counts["base"][0] == []
    assert counts["repair"][0] == [0, 1]
    assert counts["base"][1] == counts["repair"][1] == 0
    assert passes["repair"][2:] == passes["base"][2:]


@contextmanager
def _unchecked(monkeypatch, engine, view, how):
    """A pass that cannot check for an interrupted commit: a forced overflow, or a failing read."""
    with monkeypatch.context() as patch:
        if how == "overflow":
            patch.setattr(engine._config, "max_assembly_tokens", count_messages_tokens(view))
        else:
            frontier = engine._summary_frontier_nodes

            def raise_once():
                patch.setattr(engine, "_summary_frontier_nodes", frontier)
                raise sqlite3.OperationalError("synthetic read failure")

            patch.setattr(engine, "_summary_frontier_nodes", raise_once)
        yield


@pytest.mark.parametrize("how", ["overflow", "check-raises"])
def test_unchecked_pass_does_not_renew_the_limit(scenario, monkeypatch, how):
    _, engine = scenario("unchecked")
    try:
        old, _, _ = _interrupt(engine, _view(11)[:-3], "screenshot")
        eligible, repairs = _eligible_uids(engine, old), []
        for i in range(8):
            with _unchecked(monkeypatch, engine, old, how) if i % 3 == 2 else nullcontext():
                result = _retry(engine, old)
            if eligible.isdisjoint(row.get("message_uid") for row in result):
                repairs.append(i)
            engine.record_rejected_compaction()
            engine.note_turn_complete()
            engine._no_progress_hold = None
        assert repairs == [0, 1]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "on"])
@pytest.mark.parametrize("how,first", [("overflow", 0), ("check-raises", 1)])
def test_list_dropped_without_a_word_stores_fewer_copies(scenario, monkeypatch, how, first, mode):
    """A host that drops a returned list without saying so gets its first message stored again (the trigger of #3460).
    Without the repair that happened at every further call, with it at none. Since #1674 neither arm stores it again: a
    stored row with the same host id says literally the same. With ids on that rule does not apply, so the arms still
    differ there as before. Nothing but the other copies is out of view."""
    if mode == "on":
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    copies = {}
    for arm in ("base", "repair"):
        _, engine = scenario(arm)
        try:
            with monkeypatch.context() as patch:
                if arm == "base":
                    patch.setattr(engine, "_interrupted_commit", lambda *_: set())
                old, _, _ = _interrupt(engine, _view(11)[:-3], "screenshot", lose="stopped")
                with _unchecked(monkeypatch, engine, old, how):
                    _retry(engine, old)
                per_call = copies[arm] = []
                for i in range(3):
                    engine.note_turn_complete()
                    engine._no_progress_hold = None
                    result = _retry(engine, old)
                    bound = {row[0] for row in _bindings(engine)}
                    again = [row[0] for row in _rows(engine) if row[0] not in bound and row[1:3] == ("user", old[0]["content"])]
                    per_call.append(len(again))
                    assert out_of_view(engine, result) == (again if arm == "repair" and i < 2 else again[1:])
        finally:
            engine.shutdown()
    if mode == "on":  # without the repair one more copy at every call; with it none after the first
        assert copies == {"base": [1, 2, 3], "repair": [1, 1, 1]}
    else:
        assert copies == {"base": [0] * 3, "repair": [0] * 3}, first  # before #1674: as with ids on


@pytest.mark.parametrize("case", ["repeated-id", "failed-lookup"])
def test_limit_of_two_holds(scenario, monkeypatch, case):
    """A covered message that also stands in the recent part, and an ID lookup that fails without an error."""
    _, engine = scenario(case)
    try:
        old, _, _ = _interrupt(engine, _view(11)[:-3], "screenshot")
        if case == "repeated-id":
            covered = _check(engine, old)
            old.append(deepcopy(next(row for row in old if row["role"] == "user" and row["message_uid"] in covered)))
        engine.ingest(deepcopy(old))
        repairs, run, read = [], engine._compress_impl, engine._store.host_uid_bindings_for
        monkeypatch.setattr(
            engine, "_compress_impl", lambda *args, **kwargs: (repairs.append(engine._uid_resuming()), run(*args, **kwargs))[1])
        for turn in range(7):
            with monkeypatch.context() as patch:
                def locked(*args, **kwargs):
                    patch.setattr(engine._store, "host_uid_bindings_for", read)
                    raise sqlite3.OperationalError("database is locked")

                if case == "failed-lookup" and turn in (2, 5):
                    patch.setattr(engine._store, "host_uid_bindings_for", locked)
                _retry(engine, old)
            engine.record_rejected_compaction()
            engine.note_turn_complete()
            engine._no_progress_hold = None
        assert repairs == [True, True, False, False, False, False, False]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("proof", ["raises", "refuses"])
def test_unproven_list_after_a_new_summary(scenario, monkeypatch, proof):
    """The pass has saved a new summary when its proof fails: the host gets its whole list back, and the next pass repairs."""
    _, engine = scenario(proof, threshold_full_sweep_enabled=True, leaf_chunk_tokens=1000, survival_fit=True,
                         fresh_tail_pressure_yield_enabled=False, large_output_externalization_enabled=True,
                         large_output_active_replay_stubbing_enabled=True)
    try:
        engine.threshold_tokens = STUB_THRESHOLD
        old = tool_view(prefix=({"role": "user", "content": "earlier ask"}, {"role": "assistant", "content": "earlier answer"}))[1:]
        for i, row in enumerate(old):
            row.update(message_uid=f"tool-view-{i}", timestamp=1_000.0 + i)
        engine.ingest(deepcopy(old))
        _stage(engine, 0, [sid for sid, _, text, *_ in _rows(engine) if text in {"earlier ask", "earlier answer"}])
        old[0]["content"] += " edited by the host"
        assert _check(engine, old)
        leaves, guard = [], engine._guard_uid_covered_drop

        def unread(*args, **kwargs):
            if proof == "refuses":
                return []
            raise sqlite3.OperationalError("disk I/O error")

        def fail(result):
            leaves.append(engine._foreground_budget.leaves)
            with monkeypatch.context() as patch:
                patch.setattr(engine._dag, "source_message_ids", unread)
                return guard(result)

        with monkeypatch.context() as patch:
            patch.setattr(engine, "_guard_uid_covered_drop", fail)
            result = _compress(engine, old)
        assert leaves and leaves[0], "the proof has to fail after a summary was saved"
        assert [row.get("message_uid") for row in result] == [row["message_uid"] for row in old]
        assert (engine._ingest_cursor, engine._compress_host_rows_consumed) == (len(result), 0)
        assert engine._last_compression_status != "error"
        stored = _rows(engine)
        engine.note_turn_complete()
        engine._no_progress_hold = None
        recovered = _compress(engine, result)
        assert _rows(engine) == stored
        assert set(Counter(visible_nodes(engine, recovered)).values()) == {1}
        assert_visible(engine, recovered)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("fault,proven", [
    pytest.param(sqlite3.OperationalError("database is locked"), True, id="locked"),
    pytest.param(LifecyclePublicationConflictError("synthetic"), True, id="conflict"),
    pytest.param(sqlite3.OperationalError("database is locked"), False, id="locked-not-proven"),
])
def test_next_summary_that_cannot_be_saved(scenario, monkeypatch, fault, proven):
    """One summary is shown, the next was lost, and an earlier fit took some of its messages out of the list. The pass
    that cannot save a third one still shows the lost one, as today. Without the proof the host keeps its list."""
    _, engine = scenario("not-saved")
    try:
        view = _view(11)[:-3]
        engine._config.leaf_chunk_tokens = 700
        engine.ingest(deepcopy(view[:16]))
        first = _compress(engine, view[:17], force=True)
        engine.note_turn_complete()
        engine._config.leaf_chunk_tokens = SETTINGS["leaf_chunk_tokens"]
        old, lost, _ = _interrupt(engine, first + view[17:], "text")
        shown, cut = visible_nodes(engine, old), {row["message_uid"] for row in view[16:28]}
        old = [*(row for row in old if row.get("message_uid") not in cut), *_view(40)[44:]]
        assert len(shown) == 1 and lost not in shown and _check(engine, old)
        failed = []

        def fail(*args, **kwargs):
            failed.append(1)
            raise fault

        with monkeypatch.context() as patch:
            patch.setattr(engine, "_publish_leaf_node", fail)
            if not proven:
                patch.setattr(engine._dag, "source_message_ids", lambda *args, **kwargs: [])
            result = _retry(engine, old)
        assert failed and engine._last_compression_status == "error"
        if not proven:
            assert [row.get("message_uid") for row in result] == [row.get("message_uid") for row in old]
            assert (engine._ingest_cursor, engine._compress_host_rows_consumed) == (len(result), 0)
            return
        assert visible_nodes(engine, result) == [*shown, lost]
        assert engine._ingest_cursor == len(result)
        assert_visible(engine, result)
        assert not _eligible_uids(engine, result)
        stored = _rows(engine)
        engine.note_turn_complete()
        engine._no_progress_hold = None
        recovered = _retry(engine, result)
        assert engine._last_compression_status == "compacted" and _rows(engine) == stored
        assert visible_nodes(engine, recovered)[:2] == [*shown, lost] and len(visible_nodes(engine, recovered)) > 2
        assert_visible(engine, recovered)
    finally:
        engine.shutdown()


def test_fallback_does_not_spend_resume_attempts(scenario, monkeypatch):
    _, engine = scenario("fallback-attempts")
    try:
        old, node, _ = _interrupt(engine, _view(11)[:-3], "screenshot")
        eligible = _eligible_uids(engine, old)
        assert eligible
        with monkeypatch.context() as patch:
            patch.setattr(engine, "_guard_uid_covered_drop", list)
            for _ in range(2):
                result = _retry(engine, old)
                assert eligible.intersection(row.get("message_uid") for row in result)
                if result != old:
                    engine.record_rejected_compaction()
                engine.note_turn_complete()
                engine._no_progress_hold = None
        assert _check(engine, old)
        result = _retry(engine, old)
        assert eligible.isdisjoint(row.get("message_uid") for row in result)
        assert Counter(visible_nodes(engine, result))[node] == 1
        assert_visible(engine, result)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("record", ["whole", "cut", "unreadable"])
def test_copies_kept_on_purpose_stay_with_ordinary_selection(tmp_path, monkeypatch, summaries, lines, record):
    """An escape also leaves a list with a summary and the rows it covers (#1162, #2819, #3202). Nothing was interrupted
    there, so every list and every stored row is the same with and without the repair."""
    results = {}
    for arm in ("base", "repair"):
        home = tmp_path / arm
        home.mkdir()
        engine, view, _ = escape._escape_once(home, lines)
        try:
            if record == "cut":
                _trim_like_older_build(engine)
            elif record == "unreadable":
                engine._store.write_metadata_json([engine._replay_snapshot_metadata_key("retained_escape")], "{")
                engine._retained_escape_memos = {}
            view = [*view, *escape._new_turns("N", escape.TAIL // 2, 10_000.0)]
            engine.ingest(view)
            engine._ingest_cursor = len(view)
            if arm == "repair":
                assert _check(engine, view) is None  # not checked, so the limit of two is not renewed either
                with monkeypatch.context() as patch:  # without the escape record this list is a saved double list
                    patch.setattr(engine, "_retained_escape_memo_strict", lambda: (True, {}))
                    assert len(_check(engine, view)) == escape.ESCAPED - 1
            else:
                monkeypatch.setattr(engine, "_interrupted_commit", lambda *_: set())
            passes = results[arm] = []
            for turn in range(2):
                view = [*view, *escape._new_turns(f"P{turn}-", 1, 30_000.0 + 10 * turn)]
                engine.ingest(view)
                engine._ingest_cursor = len(view)
                view, _ = escape._pass(engine, view, lines)
                passes.append((deepcopy(view), _rows(engine)))
        finally:
            engine.shutdown()
    assert results["repair"] == results["base"]


def test_kept_copy_of_a_summary_that_is_not_shown_stays(tmp_path, monkeypatch, summaries, lines):
    """An escape can also summarise one message, keep its copy in the list and not show that summary (#1162). The record
    explains every covered row there, so no commit was interrupted."""
    results = {}
    for arm in ("base", "repair"):
        home = tmp_path / arm
        home.mkdir()
        engine, view = reorder._reorder(home, False)
        try:
            view, _ = reorder._passes(engine, view, 2, lines)
            view = [*view, *(row for i in range(20, 23) for row in reorder._turn(f"C{i}", 100.0 * i))]
            if arm == "repair":
                assert len(_eligible_uids(engine, view)) == 1
                assert any(node.node_id not in visible_nodes(engine, view) for node in engine._summary_frontier_nodes())
                assert _check(engine, view) is None
            else:
                monkeypatch.setattr(engine, "_interrupted_commit", lambda *_: set())
            passes = results[arm] = []
            for _ in range(6):
                view, _ = reorder._passes(engine, view, 1, lines)
                passes.append((deepcopy(view), _rows(engine)))
        finally:
            engine.shutdown()
    assert results["repair"] == results["base"]


@pytest.mark.parametrize("n", [8, 82, 257])
def test_check_statements(scenario, monkeypatch, n):
    _, engine = scenario("cost")
    try:
        if n > 8:
            _, _, view = _interrupt(engine, _view(11)[:-3], "exact", lose="stopped")
            view = view + _view(n + 11)[41:]
        else:
            view = _view(n)
        engine.ingest(deepcopy(view))
        check = getattr(engine, "_interrupted_commit", lambda *_: False)
        resolve = engine._host_uid_resolve
        statements, sizes, checked = [], [], []
        uncached = Counter()

        def observe_resolve(messages, *args, **kwargs):
            if engine._uid_recognition_enabled() and kwargs.get("fetched") is None:
                uncached[tuple(map(id, messages))] += 1
            return resolve(messages, *args, **kwargs)

        def observed(messages, tokens):
            checked.append(tuple(map(id, messages)))
            conn = engine._store.connection
            conn.set_trace_callback(statements.append)
            try:
                return check(messages, tokens)
            finally:
                conn.set_trace_callback(None)
                sizes.append(len(messages))

        monkeypatch.setattr(engine, "_interrupted_commit", observed, raising=False)
        monkeypatch.setattr(engine, "_host_uid_resolve", observe_resolve)
        _compress(engine, view)
        assert sizes == [len(view)]
        assert uncached[checked[0]] <= 1
        print(f"interrupted-commit check: {sizes[0]} rows, {len(statements)} SQL statements")
        assert len(statements) <= (len(view) // 3 if n > 8 else 0)
    finally:
        engine.shutdown()


def _check(engine, view):
    token = _UID_RECOGNITION.set((engine._uid_recognition_binding(), True, {}))
    try:
        return getattr(engine, "_interrupted_commit", lambda *_: False)(view, count_messages_tokens(view))
    finally:
        _UID_RECOGNITION.reset(token)


def _eligible_uids(engine, view):
    token = _UID_RECOGNITION.set((engine._uid_recognition_binding(), True, {}))
    try:
        return {view[index]["message_uid"] for index in engine._rows_covered_by_summaries(view)[3]}
    finally:
        _UID_RECOGNITION.reset(token)


@pytest.mark.parametrize("changed", [1, 4, 5, 8])
@pytest.mark.parametrize("merged", [False, True])
def test_leaf_majority(scenario, changed, merged):
    _, engine = scenario("majority")
    try:
        raw = _view(8)
        engine.ingest(deepcopy(raw))
        ids = [row[0] for row in _rows(engine)]
        _stage(engine, 0, ids[:8])
        engine._last_compacted_store_id = ids[7]
        visible = 1
        if merged:
            _stage(engine, ids[7], ids[8:12])
            engine._last_compacted_store_id = ids[11]
            visible = engine._dag.add_node(SummaryNode(session_id="S", depth=1, summary="Both leaves.",
                                                      source_type="nodes", source_ids=[1, 2]))
        head = {"role": "user", "content": _summary_part_text(engine._dag.get_node(visible))}
        if merged:
            raw = raw[:8] + raw[12:]
        for row in raw[:changed]:
            row["content"] = "changed " + row["content"]
        assert bool(_check(engine, [head, *raw])) == (changed < 4)
        if changed == 1 and merged:
            recovered = _retry(engine, [head, *raw])
            assert Counter(visible_nodes(engine, recovered))[visible] == 1
            assert len(recovered) < len(raw) + 1
            assert_visible(engine, recovered)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("parts", [False, True], ids=["text", "text-parts"])
def test_half_of_two_row_leaf_does_not_resume(scenario, parts):
    _, engine = scenario("half-of-two")
    try:
        raw = [_view(1)[3], *_view(4)[4:]]
        engine.ingest(deepcopy(raw))
        _stage(engine, 0, [sid for sid, *_ in _rows(engine)[:2]])
        text = _summary_part_text(engine._dag.get_node(1))
        head = {"role": "user", "content": [{"type": "text", "text": text}] if parts else text}
        retry = [head, *raw[:1], *raw[2:]]
        assert _eligible_uids(engine, retry) == {raw[0]["message_uid"]}
        assert not _check(engine, retry)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("session", ["child", "fork", "S"], ids=["compression-child", "fork", "two-engines"])
def test_store_boundary(scenario, session):
    path, first = scenario("shared-store", session if session == "child" else "S")
    second = None
    try:
        raw = _view(11)[:-3]
        raw[2]["content"] = deepcopy(PIXELS)
        if session == "S":
            first.ingest(deepcopy(raw[:-1]))
            second = _reopen(path)
        elif session == "fork":
            old, node, _ = _interrupt(first, raw, "screenshot", small=True)
            second = _reopen(path, "fork")
            assert not _check(second, old)
            assert not _eligible_uids(second, old)
            result = _compress(second, old)
            assert node not in visible_nodes(second, result)
            assert_visible(second, result)
            return
        old, node, _ = _interrupt(second or first, raw, "screenshot", small=True)
        assert _check(first, old)
        recovered = _retry(first, old)
        assert Counter(visible_nodes(first, recovered))[node] == 1
        emitted = [row["message_uid"] for row in recovered if row.get("message_uid")]
        assert len(emitted) == len(set(emitted))
        assert len(recovered) < len(old)
        assert_visible(first, recovered)
    finally:
        if second is not None:
            second.shutdown()
        first.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
def test_second_copies_do_not_resume(scenario, monkeypatch, mode):
    results, hits = {}, []
    for arm in ("base", "repair"):
        path, engine = scenario(arm)
        try:
            monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "shadow")
            raw = _view(8)
            engine.ingest(deepcopy(raw))
            first = [row[0] for row in _rows(engine)]
            _stage(engine, 0, first[:8])
            # Seed the durable result of the older cold-ingest copy path in both arms.
            engine._store.append_batch("S", [dict(raw[0], content="edited user row"), *deepcopy(raw[1:8])],
                                       conversation_id="conv")
            engine.shutdown()
            engine = _reopen(path)
            head = {"role": "user", "content": _summary_part_text(engine._dag.get_node(1))}
            retry = [head, raw[7], *raw[8:]]
            with monkeypatch.context() as patch:
                check = engine._interrupted_commit
                patch.setenv("LCM_HOST_MESSAGE_UID", mode)

                def observe(*args):
                    interrupted = arm == "repair" and check(*args)
                    if arm == "repair":
                        hits.append(interrupted)
                    return interrupted

                patch.setattr(engine, "_interrupted_commit", observe)
                passes = []
                for i in range(32, 48, 4):
                    retry = _retry(engine, retry)
                    coverage = {sid for node in visible_nodes(engine, retry)
                                for sid in engine._dag.source_message_ids(node, limit=2**63 - 1)}
                    bindings = engine._store.host_uid_bindings_for(
                        engine._host_uid_lineage_key()[0], {row["message_uid"] for row in raw},
                    )
                    covered = {uid for uid, matches in bindings.items() if any(sid in coverage for sid, _ in matches)}
                    passes.append((retry, _rows(engine), covered))
                    engine.note_turn_complete()
                    retry = [*retry, *_view(12)[i:i + 4]]
                results[arm] = passes
        finally:
            engine.shutdown()
    print(f"second-copy state checks in {mode}: {sum(map(bool, hits))} true out of {len(hits)}")
    for retry, ((base, base_rows, _), (repair, repair_rows, covered)) in enumerate(
        zip(results["base"], results["repair"]), 1
    ):
        sizes = [(len(rows), count_messages_tokens(rows)) for rows in (base, repair)]
        emitted = {row.get("message_uid") for row in repair}
        base_uids = {uid for row in base if (uid := row.get("message_uid")) in {r["message_uid"] for r in raw}}
        assert repair_rows == base_rows, (retry, sizes)
        assert base_uids <= emitted | covered, (retry, sizes, base_uids - emitted - covered)
        assert repair == base, (retry, sizes)
    assert not any(hits)


@pytest.mark.parametrize("case", ["shown-twice", "same-text"])
def test_uncovered_message_is_not_taken_for_a_covered_one(scenario, monkeypatch, case):
    """A host can show one message twice (#563), and a short text can come again later (#1555)."""
    stored = {}
    for arm in ("base", "repair"):
        _, engine = scenario(arm)
        try:
            old, node, _ = _interrupt(engine, _view(11)[:-3], "screenshot", lose="stopped")
            more = _view(14)[41:]
            covered = [row for row in old if row["role"] == "user"][1]
            late = next(row for row in more if row["role"] == "user")
            if case == "same-text":
                late["content"] = covered["content"]
            view = [*old, *more]
            if case == "shown-twice":
                view.insert(view.index(late) + 1, deepcopy(late))
            engine.ingest(deepcopy(view))
            leaving = _check(engine, view)
            assert covered["message_uid"] in leaving and late["message_uid"] not in leaving
            if arm == "base":
                monkeypatch.setattr(engine, "_interrupted_commit", lambda *_: set())
            result = _retry(engine, view)
            assert_visible(engine, result)
            if arm == "repair":
                assert visible_nodes(engine, result).count(node) == 1
                assert len(result) < len(old)
            stored[arm] = _rows(engine)
        finally:
            engine.shutdown()
    assert stored["repair"] == stored["base"]


def test_quoted_summary_does_not_count(scenario):
    _, engine = scenario("quote")
    try:
        old, node, _ = _interrupt(engine, _view(11)[:-3], "screenshot")
        old[2]["content"] = _summary_part_text(engine._dag.get_node(node))
        assert _check(engine, old)
        output = _retry(engine, old)
        assert Counter(visible_nodes(engine, output))[node] == 1
        assert old[2]["content"] in [row["content"] for row in output if row["role"] == "tool"]
    finally:
        engine.shutdown()


def _tool_loop():
    turns = _view(32)
    request = dict(turns[0], content="Keep investigating.\n\n---\n\nSave every finding from the tools.")
    return [request, *(row for row in turns if row["role"] != "user")]


@pytest.mark.parametrize("mode", ["shadow", "on"])
def test_long_tool_loop_keeps_request(scenario, monkeypatch, mode):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    outcomes = {}
    for arm in ("base", "repair", "control"):
        path, engine = scenario(arm)
        try:
            raw = _tool_loop()
            old, node, published = _interrupt(engine, raw, "text", lose="stopped", small=True)
            source = raw[0]["content"]
            request_id = next(sid for sid, role, text, *_ in _rows(engine) if role == "user" and text == source)
            assert request_id in _sources(engine, [node])
            if arm == "control":
                output = published
            else:
                engine.shutdown()
                engine = _reopen(path)
                assert _check(engine, old)
                with monkeypatch.context() as patch:
                    if arm == "base":
                        patch.setattr(engine, "_interrupted_commit", lambda *_: False)
                    output = _retry(engine, old)
            outcomes[arm] = output, _rows(engine)
            if arm != "base":
                objective = engine_module._PRESERVED_OBJECTIVE_CONTEXT_PREFIX + "\n" + source
                assert any(row["role"] == "user" and (
                    row["content"] == source or row["content"] == objective
                    or row["content"].startswith(objective + "\n\n---\n\n")
                ) for row in output)
                assert_visible(engine, output)
        finally:
            engine.shutdown()
    base, repair = outcomes["base"], outcomes["repair"]
    assert repair[1] == base[1]
    assert len(repair[0]) <= len(base[0])
    assert count_messages_tokens(repair[0]) <= count_messages_tokens(base[0])


@pytest.mark.parametrize("head", ["objective", "tool-quote", "user-quote"])
def test_shown_summary_ignores_quotes(scenario, monkeypatch, head):
    outcomes = {}
    for arm in ("base", "repair"):
        _, engine = scenario(arm)
        try:
            raw = _tool_loop()
            source = raw[0]["content"]
            engine.ingest(deepcopy(raw))
            stored = [row[0] for row in _rows(engine)]
            _stage(engine, 0, stored[:10])
            summary = _summary_part_text(engine._dag.get_node(1))
            content = engine_module._PRESERVED_OBJECTIVE_CONTEXT_PREFIX + "\n" + source + "\n\n---\n\n" + summary
            if head == "objective":
                view = [{"role": "user", "content": content}, raw[9], *raw[10:]]
            else:
                view = [raw[9], *raw[10:]]
                if head == "tool-quote":
                    view[2] = dict(view[2], content=summary)
                else:
                    quote = dict(raw[0], message_uid="quoted-summary", content=summary, timestamp=2000.0)
                    engine.ingest([*raw, quote])
                    view.insert(-2, quote)
            assert len(_eligible_uids(engine, view)) == 1
            assert bool(_check(engine, view)) == (head != "objective")
            with monkeypatch.context() as patch:
                if arm == "base":
                    patch.setattr(engine, "_interrupted_commit", lambda *_: False)
                outcomes[arm] = _retry(engine, view), _rows(engine)
        finally:
            engine.shutdown()
    assert outcomes["repair"][1] == outcomes["base"][1]
    if head == "objective":
        assert outcomes["repair"] == outcomes["base"]


@pytest.mark.parametrize("resumes", [False, True], ids=["today", "resumed"])
def test_resume_behind_old_summaries_larger_than_a_chunk(scenario, monkeypatch, resumes):
    """Two old summaries fill the head of the list and a third was lost. Today the pass cannot save the next one and the
    lost one stays out of the list; a resumed pass shows all three once."""
    _, engine = scenario("old-head")
    try:
        view = _view(14)
        engine.ingest(deepcopy(view))
        ids, frontier = [row[0] for row in _rows(engine)], 0
        for start in (0, 8):
            source = ids[start:start + 8]
            node = SummaryNode(session_id="S", source_ids=source, summary=f"Earlier turns {start}." + " alpha beta" * 1800,
                               token_count=3600)
            engine._dag.add_node(node, before_commit=lambda conn, node_id, expected=frontier, covered=source: (
                engine._lifecycle.stage_compaction_publication(conn, "conv", "S", node_id, expected, covered)))
            frontier = source[-1]
        engine._last_compacted_store_id = frontier
        head = {"role": "user", "content": "\n\n---\n\n".join(_summary_part_text(engine._dag.get_node(node)) for node in (1, 2))}
        engine._mint_engine_uids([(head, "summary", None, "summary")])
        engine._host_uid_record_engine([head])
        assert count_messages_tokens([head]) > engine._config.leaf_chunk_tokens
        short = {"role": "user", "content": _summary_part_text(engine._dag.get_node(2))}
        engine._ingest_cursor = len(view) - 15
        engine._pending_emission_candidates = [
            {"kind": "summary", "span": short["content"], "row": short, "full_identity": _emission_identity(short)}]
        engine._record_compress_commit_proof(view, [short, *view[16:]])  # the last proof describes another head
        engine._persist_compress_commit_proof(engine._compress_commit_proof)
        _stage(engine, frontier, ids[16:48])  # the commit that the host never took over
        view[18]["content"] = "host changed this result"
        saved = [head, *view[16:]]
        covered = _check(engine, saved)
        assert covered
        if not resumes:
            monkeypatch.setattr(engine, "_interrupted_commit", lambda *_: set())
        result = _retry(engine, saved)
        if not resumes:
            assert (engine._last_compression_status, visible_nodes(engine, result)) == ("error", [1, 2])
            return
        assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
        assert covered.isdisjoint(row.get("message_uid") for row in result)
        assert Counter(visible_nodes(engine, result)) == Counter({1: 1, 2: 1, 3: 1})
        assert_visible(engine, result)
    finally:
        engine.shutdown()


def test_kept_host_list_counts_no_row_as_taken_out(scenario, monkeypatch):
    """A pass that keeps the host's list for another reason (#3248, the flag is forged here) took nothing out."""
    _, engine = scenario("kept-list")
    try:
        old, _, _ = _interrupt(engine, _view(11)[:-3], "screenshot")
        finish = engine._finish_without_leaf

        def keep(state, *args):
            assert engine._uid_resume_trimmed(state) and engine._compress_host_rows_consumed
            state.skipped_unprojected_summary_head = True
            return finish(state, *args)

        monkeypatch.setattr(engine, "_finish_without_leaf", keep)
        result = _retry(engine, old)
        assert [row["message_uid"] for row in result] == [row["message_uid"] for row in old]
        assert (engine._ingest_cursor, engine._compress_host_rows_consumed) == (len(result), 0)
    finally:
        engine.shutdown()


def test_leading_system_message_never_leaves(scenario):
    """The system message stays in front of the list, also if a committed summary covers its stored row."""
    _, engine = scenario("leading")
    try:
        system = {"role": "system", "content": "Standing instructions.", "message_uid": "system-row", "timestamp": 999.0}
        view = [system, *_view(8)]
        engine.ingest(deepcopy(view))
        _stage(engine, 0, [row[0] for row in _rows(engine)][:9])
        resolved = engine._store.host_uid_bindings_for(engine._host_uid_lineage_key()[0], {"system-row"})
        assert resolved  # the host's id leads to a stored row, so only its place protects it
        eligible = _eligible_uids(engine, view)
        assert eligible and "system-row" not in eligible
        result = _retry(engine, view)
        assert result[0]["role"] == "system" and "Standing instructions." in str(result[0]["content"])
        assert_visible(engine, result)
    finally:
        engine.shutdown()


def test_summary_coverage_limits_leaves_and_preserves_groups(scenario):
    _, engine = scenario("coverage")
    try:
        raw = _view(6)
        engine.ingest(deepcopy(raw))
        ids = [row[0] for row in _rows(engine)]
        _stage(engine, 0, ids[:12])
        _stage(engine, ids[11], ids[12:])
        request = engine._store.get_batch([ids[0]])[ids[0]]
        assert engine._write_retained_user_anchor(request)
        raw[4] = dict(raw[4], content="changed request")
        raw[6] = dict(raw[6], content="changed tool result")
        token = _UID_RECOGNITION.set((engine._uid_recognition_binding(), True, {}))
        try:
            _, _, tail, covered = engine._rows_covered_by_summaries(raw, leaves={1})
            assert covered == {i: ids[i] for i in [1, 2, 3, 7, 8, 9, 10, 11]}
            later = engine._rows_covered_by_summaries(raw, leaves={2})[3]
            assert later and all(12 <= i < tail for i in later) and tail < len(raw)
            assert engine._rows_covered_by_summaries(raw)[3] == covered | later
            assert engine._rows_covered_by_summaries(raw, leaves=set())[3] == {}
        finally:
            _UID_RECOGNITION.reset(token)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
@pytest.mark.parametrize("case", ["screenshots-and-restart", "merged", "merged-cap-restart", "tool-loop", "cut-head"])
def test_normal_session(scenario, monkeypatch, mode, case):
    outcomes, hits = {}, []
    for arm in ("base", "repair"):
        path, engine = scenario(arm)
        try:
            with monkeypatch.context() as patch:
                patch.setenv("LCM_HOST_MESSAGE_UID", mode)
                view, passes = [], []
                turns = 96 if case == "merged-cap-restart" else 24
                config = dict(incremental_max_depth=3, condensation_fanin=2, l3_truncate_tokens=1)
                if case == "merged-cap-restart":
                    config["max_assembly_tokens"] = 30_000
                for field, value in config.items():
                    setattr(engine._config, field, value)
                check = getattr(type(engine), "_interrupted_commit", lambda *_: False)

                def observe(engine, messages, tokens):
                    active = arm == "repair" and check(engine, messages, tokens)
                    if active:
                        hits.append(len(messages))
                    return active

                patch.setattr(type(engine), "_interrupted_commit", observe, raising=False)
                sample = _view(turns + 1)
                for n in range(turns):
                    if (case == "merged-cap-restart" and n == 90
                            or case == "screenshots-and-restart" and n == 12):
                        engine.shutdown()
                        engine = _reopen(path)
                        for field, value in config.items():
                            setattr(engine._config, field, value)
                    turn = sample[4 * n:4 * n + 4]
                    if n and case == "tool-loop":
                        turn = turn[1:3]
                    if n % 7 == 2 and case.startswith("screenshots"):
                        turn[2]["content"] = deepcopy(PIXELS)
                    view = [*view, *turn]
                    engine.ingest(deepcopy(view))
                    engine.note_turn_complete()
                    if n % 7 == 2 and case.startswith("screenshots"):
                        turn[2]["content"] = GATEWAY_TEXT
                    if n >= 8 and n % 4 == 0:
                        view = _compress(engine, view, force=True)
                        passes.append((view, _rows(engine)))
                        if case == "cut-head":
                            view = [dict(row, content=row["content"][:70]) if visible_nodes(engine, [row]) else row
                                    for row in view]
                outcomes[arm] = passes, _rows(engine)
        finally:
            engine.shutdown()
    assert outcomes["repair"] == outcomes["base"], hits


def test_audit_counts_one_piece_of_text_once(scenario):
    _, engine = scenario("audit")
    try:
        engine.ingest([{"role": "user", "content": "ship"}, {"role": "assistant", "content": "ship today"}])
        assert out_of_view(engine, [{"role": "assistant", "content": "I said: ship today"}])
        assert not out_of_view(engine, [{"role": "assistant", "content": "ship. I said: ship today"}])
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mixed", [False, True], ids=["ids", "some-without-id"])
@pytest.mark.parametrize("quote", [False, True], ids=["plain", "quoted"])
def test_no_room_for_the_summary(scenario, quote, mixed):
    """After a restart with a small window the list has no room for the summary. A message that quotes the summary
    does not show it, and a changed message that has no ID must not get lost unnoticed."""
    path, engine = scenario("no-room")
    try:
        old, node, _ = _interrupt(engine, _view(11)[:-3], "screenshot")
        part = _summary_part_text(engine._dag.get_node(node))
        engine.shutdown()
        engine = _reopen(path, context_length=4096, survival_fit=False)
        engine.threshold_tokens = 3500
        old[-1]["content"] = "detail " * 2050 + (f"\nYou wrote this:\n\n{part}" if quote else "")
        eligible = _check(engine, old)
        assert eligible
        if mixed:
            for row in old[:-1]:
                if row["message_uid"] not in eligible:
                    row.pop("message_uid")
        result = _compress(engine, old)
        assert [(row["role"], row.get("message_uid")) for row in result] == [
            (row["role"], row.get("message_uid")) for row in old]
        assert any(row.get("content") == GATEWAY_TEXT for row in result)
        assert engine._uid_resume_refusals.get(engine._uid_recognition_binding(), 0) == 0
    finally:
        engine.shutdown()


@pytest.mark.parametrize("saved", [False, True], ids=["next-fails", "next-saved"])
def test_quoted_summaries_do_not_prove_the_list(scenario, monkeypatch, saved):
    """The list does not show the earlier summaries, but the newest message quotes them. The next one fails or is saved."""
    _, engine = scenario("quoted")
    try:
        view = _view(11)[:-3]
        engine._config.leaf_chunk_tokens = 700
        engine.ingest(deepcopy(view[:16]))
        first = _compress(engine, view[:17], force=True)
        engine.note_turn_complete()
        engine._config.leaf_chunk_tokens = SETTINGS["leaf_chunk_tokens"]
        old, lost, _ = _interrupt(engine, first + view[17:], "text")
        shown, cut = visible_nodes(engine, old), {row["message_uid"] for row in view[16:28]}
        old = [*(row for row in old if row.get("message_uid") not in cut), *_view(40)[44:]]
        engine.context_length = 8192
        old[-1]["content"] += "\nYou wrote this:\n\n" + "\n\n---\n\n".join(
            _summary_part_text(engine._dag.get_node(node)) for node in [*shown, lost])
        assert _check(engine, old)
        publish, calls = engine._publish_leaf_node, []

        def next_summary(*args, **kwargs):
            calls.append(1)
            if not saved:
                raise sqlite3.OperationalError("database is locked")
            return publish(*args, **kwargs)

        guard = engine._guard_uid_covered_drop

        def without_earlier(result):  # the pass that saves has room for all: take the earlier summaries out before the proof
            text = result[0]["content"]
            for node in [*shown, lost]:
                part = "\n\n---\n\n" + _summary_part_text(engine._dag.get_node(node))
                assert text.count(part) == 1
                text = text.replace(part, "")
            result[0] = {**result[0], "content": text}
            return guard(result)

        monkeypatch.setattr(engine, "_publish_leaf_node", next_summary)
        if saved:
            monkeypatch.setattr(engine, "_guard_uid_covered_drop", without_earlier)
        result = _retry(engine, old)
        assert calls and (engine._last_compression_status == "error") == (not saved)
        assert [row.get("message_uid") for row in result] == [row.get("message_uid") for row in old]
        assert engine._ingest_cursor == len(result)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("lost", ["id", "no-id", "quoted-result"])
def test_unsaved_pass_that_loses_one_more_message(scenario, monkeypatch, lost):
    """The earlier summary is shown and the next one cannot be saved. A list that lacks one uncovered message is not
    returned. A tool result is lost even if another message quotes it: its call would stand there without a result."""
    _, engine = scenario("one-more")
    try:
        old, node, _ = _interrupt(engine, _view(11)[:-3], "screenshot")
        old += _view(40)[44:]
        eligible = _check(engine, old)
        if lost == "quoted-result":
            victim = next(row for row in old if row["role"] == "tool" and row["content"] == GATEWAY_TEXT)
            old[-1]["content"] += "\n" + GATEWAY_TEXT
        else:
            victim = next(row for row in reversed(old[:-1]) if row["role"] == "assistant" and not row.get("tool_calls"))
        assert victim["message_uid"] not in eligible
        if lost != "id":
            victim.pop("message_uid")
        guard, before = engine._guard_uid_covered_drop, []

        def lose(result):
            before.append((visible_nodes(engine, result), sum(row.get("content") == victim["content"] for row in result)))
            result[:] = [row for row in result if row.get("content") != victim["content"]]
            return guard(result)

        def locked(*args, **kwargs):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(engine, "_guard_uid_covered_drop", lose)
        monkeypatch.setattr(engine, "_publish_leaf_node", locked)
        result = _retry(engine, old)
        assert before == [([node], 1)] and engine._last_compression_status == "error"
        assert sum(row.get("content") == victim["content"] for row in result) == 1
        assert eligible <= {row.get("message_uid") for row in result}
    finally:
        engine.shutdown()


@pytest.mark.parametrize("lose", ["stopped", "refused"])
@pytest.mark.parametrize("words", ["", "\n\nand one thing more"], ids=["alone", "words-behind"])
def test_host_task_list_among_the_covered_messages(scenario, monkeypatch, words, lose):
    """The host's old task list stands among the covered messages, and the store has no row for it. After a restart
    it can be the only copy: the host keeps it when its own task store is empty. So it never leaves the list
    unnoticed. The first pass returns the host's list, the next one the repaired list with the task list in it."""
    tasks = engine_module._PRESERVED_TODO_CONTEXT_PREFIX + "\n- [>] 1. first step (in_progress)\n- [ ] 2. second step (pending)"
    kept = lambda view: [row["content"] for row in view if row.get("message_uid") == "task-list"]  # noqa: E731
    stored = {}
    for arm in ("base", "repair"):
        path, engine = scenario(arm)
        with monkeypatch.context() as patch:
            if arm == "base":
                patch.setattr(type(engine), "_interrupted_commit", lambda *_: False)
            try:
                old, node, _ = _interrupt(engine, _view(11)[:-3], "exact", lose=lose)
                at = next(i for i, row in enumerate(old) if i > 6 and row["role"] == "user")
                old.insert(at, {"role": "user", "content": tasks + words, "message_uid": "task-list",
                                "timestamp": old[at]["timestamp"] - .5})
                if lose == "stopped":
                    engine.shutdown()
                    engine = _reopen(path)
                eligible = _check(engine, old)
                first = _retry(engine, old)
                assert not engine._last_compress_leaves[1]
                second = _retry(engine, first)  # the host saved the first list
                stored[arm] = _rows(engine)
                assert len(first) == len(old) and kept(first) == kept(second) == [tasks + words]
                if arm == "base":
                    assert len(second) == len(old)
                    continue
                assert eligible and "task-list" not in eligible and eligible <= engine._row_uids(first)
                # The first question stands joined behind the summary, as in the base.
                assert eligible & engine._row_uids(second) == {old[0]["message_uid"]}
                assert visible_nodes(engine, second) == [node] and len(second) == 4
                assert_visible(engine, second)
            finally:
                engine.shutdown()
    assert stored["repair"] == stored["base"]


@pytest.mark.parametrize("message", ["merged-reply", "first-question"])
def test_message_that_stands_in_another_one_is_not_lost(scenario, monkeypatch, message):
    """No new summary is saved. A plain message without an ID is merged into its neighbour or stands behind the
    summary: nothing is lost, and the repaired list is returned."""
    _, engine = scenario("merged")
    try:
        old, node, _ = _interrupt(engine, _view(11)[:-3], "exact" if message == "first-question" else "screenshot")
        text = "a message of its own"
        if message == "first-question":
            old[0]["content"] = text
            old[0].pop("message_uid")
        else:
            old += [{"role": "assistant", "content": "first reply", "message_uid": "tail-1"}, {"role": "assistant", "content": text + " \n"}]
        eligible = _check(engine, old)
        assert eligible
        result = _retry(engine, old)
        assert not engine._last_compress_leaves[1]
        assert visible_nodes(engine, result) == [node] and not eligible & engine._row_uids(result)
        assert sum(str(row.get("content")).count(text) for row in result) == 1 and len(result) < len(old) / 2
    finally:
        engine.shutdown()


def test_request_that_quotes_earlier_summaries(scenario):
    """The host joins the summary and the request into one message. A later list keeps that message as the request,
    behind it stand the summaries of this list: they are the ones that count."""
    _, engine = scenario("long-request", fresh_tail_count=4)
    number = [0]

    def row(role, content, **extra):
        number[0] += 1
        return {"role": role, "content": content, "message_uid": f"q{number[0]}", "timestamp": 1000.0 + number[0], **extra}

    def step(k):
        ids = [f"t{k}-{i}" for i in range(2)]
        return [row("assistant", f"step {k}", tool_calls=[{"id": i, "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
                                                           for i in ids]),
                *(row("tool", f"result {i} " + "data " * 300, tool_call_id=i, tool_name="read_file") for i in ids)]

    def joined(view):
        out = []
        for message in view:
            if out and message["role"] == out[-1]["role"] == "user":
                absorbed = [*(out[-1].get("_absorbed_message_uids") or ()), message["message_uid"]]
                out[-1] = {**out[-1], "content": out[-1]["content"] + "\n\n" + message["content"], "_absorbed_message_uids": absorbed}
            else:
                out.append(deepcopy(message))
        return out

    def pass_over(view):
        engine.ingest(deepcopy(view))
        result = _compress(engine, view, current_tokens=max(THRESHOLD + 1, count_messages_tokens(view)), force=True)
        engine.note_turn_complete()
        engine._no_progress_hold = None
        return result

    try:
        view = []
        for turn in range(3):
            for k in range(4):
                view += [row("user", f"question {turn}-{k} " + "words " * 200), row("assistant", f"answer {turn}-{k} " + "words " * 400)]
            view += [row("user", "the long request"), *step(100)] if turn == 2 else []
            view = joined(pass_over(view))
        for k in range(8):
            view += step(k)
        pass_over(view)
        engine.record_rejected_compaction()
        view = deepcopy(view)
        next(message for message in view if message["role"] == "tool")["content"] = "[cleared by the host]"
        for k in range(8, 14):
            view += step(k)
        assert _check(engine, view)
        result = pass_over(view)
        assert len(result) < 12 < len(view), (len(view), len(result))
        assert_visible(engine, result)
    finally:
        engine.shutdown()


def test_repeated_id_in_the_tail_spends_no_attempt(scenario, monkeypatch):
    """Cleaning up the host's list merges two equal replies. With a proof that cannot run, that is no repaired list."""
    _, engine = scenario("repeated-tail")
    try:
        old, _, _ = _interrupt(engine, _view(11)[:-3], "screenshot")
        eligible = _check(engine, old)
        reply = next(row for row in old if row["role"] == "assistant" and row.get("content")
                     and not row.get("tool_calls") and row["message_uid"] in eligible)
        old.extend([deepcopy(reply), deepcopy(reply)])
        engine.ingest(deepcopy(old))
        guard, failed = engine._guard_uid_covered_drop, []

        def fail(result):
            with monkeypatch.context() as patch:
                patch.setattr(engine._dag, "source_message_ids", lambda *args, **kwargs: 1 / 0)
                try:
                    return guard(result)
                except ZeroDivisionError:
                    failed.append(1)
                    raise

        with monkeypatch.context() as patch:
            patch.setattr(engine, "_guard_uid_covered_drop", fail)
            for _ in range(2):
                _retry(engine, old)
                engine.record_rejected_compaction()
                engine.note_turn_complete()
                engine._no_progress_hold = None
        assert failed and engine._uid_resume_refusals.get(engine._uid_recognition_binding(), 0) == 0
        healthy = _retry(engine, old)
        assert eligible.intersection(row.get("message_uid") for row in healthy) == {reply["message_uid"]}
    finally:
        engine.shutdown()


def test_invalid_id_on_an_old_summary(scenario):
    """A host value that is no valid ID counts as none, also where the attempts are counted."""
    _, engine = scenario("invalid-id")
    try:
        old, node, _ = _interrupt(engine, _view(11)[:-3], "screenshot")
        old.insert(0, {"role": "user", "content": _summary_part_text(engine._dag.get_node(node)), "message_uid": ["x"]})
        eligible = _check(engine, old)
        assert eligible
        result = _retry(engine, old)
        assert visible_nodes(engine, result) == [node]
        assert eligible.isdisjoint(row.get("message_uid") for row in result)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("kind", ["screenshot", "text"])
@pytest.mark.parametrize("tail,limit", [(0, 12_000), (1_200, 16_000), (3_000, 7_000), (6_000, 4_000)])
def test_host_that_retries_until_the_request_fits(scenario, kind, tail, limit):
    """#3448: after a rejected request the host asks again with a smaller target. With an interrupted commit in its
    list it never needs more attempts than without the repair, and keeps at least as much in view."""
    outcome = {}
    for arm in ("base", "repair"):
        _, engine = scenario(arm, survival_fit=True)
        try:
            view = _view(11)[:-3]
            view[-1]["content"] += " more" * tail
            view, _, _ = _interrupt(engine, view, kind)
            if arm == "base":
                engine._interrupted_commit = lambda *_: None
            attempts = 0
            while engine._survival_measure(view) + 1_000 > limit and attempts < 6:
                attempts += 1
                view = _compress(engine, view, current_tokens=engine._survival_measure(view) + 1_000, bypass_cooldown=True)
                engine._no_progress_hold = None
            calls = Counter(call["id"] for row in view for call in row.get("tool_calls") or ())
            assert calls == Counter(row["tool_call_id"] for row in view if row["role"] == "tool")
            outcome[arm] = attempts, set(out_of_view(engine, view)), _rows(engine)
        finally:
            engine.shutdown()
    (base, base_missing, base_rows), (repair, missing, rows) = outcome["base"], outcome["repair"]
    assert 0 < repair <= base
    assert missing <= base_missing and rows == base_rows


@pytest.mark.parametrize("extra", ["", "\n\nplease retain these new words"], ids=["task-list", "task-list-and-words"])
def test_joined_task_list_stays_in_view(scenario, extra):
    """A task list that Hermes joins to an older covered user message counts as known and is not stored, so the repair
    keeps the message that carries it in the list: what the store does not hold must not leave the chat (#3532)."""
    from tests.test_issue_1674_known_ids import TASKS

    path, engine = scenario("repair")
    try:
        old, _node, _ = _interrupt(engine, _view(11)[:-3], "screenshot", lose="stopped")
        old[4]["content"] += "\n\n" + TASKS + extra
        for row in old:
            row["timestamp"] += 10000
        engine.shutdown()
        engine = _reopen(path)
        _check(engine, old)
        got = _retry(engine, old)
        key = extra.strip() or "check the logs"
        stored = [row for row in engine._store.get_session_messages("S") if key in str(row["content"])]
        assert stored or any(key in str(message.get("content")) for message in got), len(got)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("lose", ["stopped", "refused"])
@pytest.mark.parametrize("shape", ["words", "out-of-band"])
def test_user_text_survives_an_exact_replay(scenario, monkeypatch, lose, shape):
    """With host IDs on, after an interrupted pass the host sends the same list again, but an older covered user
    message now carries words of the user that its stored row does not hold (after a closed task list, or an
    out-of-band message delivered mid-turn). Those words stay in the list or the store, and the next ordinary pass
    still shrinks the list (#3532). Host text alone, such as a task list or a model-switch note, is passing host text
    that is not stored, and a replay rebuilt from the committed summary can leave it out, as the docs say."""
    from tests.test_issue_1674_known_ids import TASKS

    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    path, engine = scenario("repair")
    try:
        old, _node, _ = _interrupt(engine, _view(11)[:-3], "exact", lose=lose)
        if shape == "words":
            key = "retain-this-sentence"
            old[4]["content"] += "\n\n" + TASKS + "\n[End of preserved task list]\n\n" + key
        else:
            key = "review-steer"
            old[4]["content"] += ("\n\n[OUT-OF-BAND USER MESSAGE \u2014 a direct message from the user, delivered "
                                  "mid-turn; not tool output]\n" + key + "\n[/OUT-OF-BAND USER MESSAGE]")
        if lose == "stopped":
            engine.shutdown()
            engine = _reopen(path)
        got = _retry(engine, old)
        stored = [row for row in engine._store.get_session_messages("S") if key in str(row["content"])]
        assert stored or any(key in str(message.get("content")) for message in got), len(got)
        more = _view(22)[len(_view(11)):]
        for i, row in enumerate(more):
            row["message_uid"] = f"more-{i}"
            row["timestamp"] += 20000
        listed = got + more
        engine.note_turn_complete()
        engine.ingest(deepcopy(listed[:-1]))
        engine._config.leaf_chunk_tokens = 700
        assert len(_compress(engine, listed, force=True)) < len(listed)
    finally:
        engine.shutdown()


@pytest.mark.parametrize(("tail", "first", "step"), [(2, 33, 32), (24, 161, 160)])
def test_a_joined_task_list_does_not_stop_ordinary_compaction(scenario, monkeypatch, tail, first, step):
    from tests.test_issue_1674_known_ids import TASKS
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    path, engine = scenario("ordinary", fresh_tail_count=tail, threshold_full_sweep_enabled=True,
                            leaf_chunk_tokens=24000, survival_fit=True, dynamic_leaf_chunk_enabled=True)
    try:
        engine.threshold_tokens = 7000 if tail == 24 else 4000
        turns, view = _view(162), []
        for i in range(4):
            view += turns[(first + (i - 1) * step if i else 0):first + i * step]
            engine.ingest(deepcopy(view))
            engine.note_turn_complete()
            out = _compress(engine, view)
            # The host joins a task list to the last user message once; later passes still shrink the list (#3532).
            assert not i or len(out) < len(view), (i, len(view), len(out))
            view = deepcopy(out)
            if i == 0:
                last = next(m for m in reversed(view) if m["role"] == "user")
                last["content"] += "\n\n" + TASKS
    finally:
        engine.shutdown()
