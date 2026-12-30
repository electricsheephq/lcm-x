"""Prepared leaves must account for every host row their publication removes."""

import json
import logging
import random
import time
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import pytest

from hermes_lcm import escalation, externalize, host_uid_emit, leaf_prep, reconcile
from hermes_lcm.compaction import _has_embedded_payload_marker
from hermes_lcm.message_content import normalize_content_value
from tests.harness import engine_context, pin_char_counter
from tests.invariants.test_p1e_cold_tails import committed_rows
from tests.test_host_uid_shadow import _m, _state_db

pytestmark = pytest.mark.issue(3191)
START = 1_795_000_000
PROMPT = 20_520
SUMMARY = "Earlier turns.\nExpand for details about: turns"


@pytest.fixture(params=["on", None], ids=["uids-on", "uids-unset"])
def uid_mode(monkeypatch, request):
    if request.param is None:
        monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    else:
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", request.param)
    return request.param


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    pin_char_counter(monkeypatch)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: SUMMARY)
    monkeypatch.setattr(leaf_prep, "hermes_auxiliary_compression_max_concurrency", lambda _home: 2)
    monkeypatch.setattr(leaf_prep, "time", SimpleNamespace(monotonic=lambda: 100.0))
    monkeypatch.setattr(time, "time", lambda: float(START))
    monkeypatch.setattr(time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(time, "perf_counter", lambda: 100.0)


def _home(path):
    home = path / "home"
    home.mkdir(parents=True)
    _state_db(home, [("S", None, None)])


def _session(path, *, budget=300, sweep=False, **overrides):
    settings = dict(
        window=40_000, conversation_id="conv", platform="telegram",
        fresh_tail_count=2, leaf_chunk_tokens=budget,
        dynamic_leaf_chunk_max=budget, temporal_rollups_enabled=False,
        embeddings_enabled=False, background_leaf_prep_enabled=True, context_threshold=0.5,
        threshold_full_sweep_enabled=sweep, depth_target_ratio=0.0,
    )
    return engine_context(path, **(settings | overrides))


def _message(label, length=100, role="user", **extra):
    return _m(role, f"row {label} " + "x" * length, START + label * 10, f"row-{label}", **extra)


def _observe_summary_inputs(monkeypatch):
    inputs = []
    invoke = escalation._invoke_summary_llm

    def observe(prompt, *args, **kwargs):
        inputs.append(prompt)
        return invoke(prompt, *args, **kwargs)

    monkeypatch.setattr(escalation, "_invoke_summary_llm", observe)
    return inputs


def _rows(engine):
    return committed_rows(engine._store.db_path, "S")


def _prepare(engine, monkeypatch, through):
    prep = leaf_prep._LeafPrep()
    monkeypatch.setattr(leaf_prep, "_LEAF_PREP", prep)
    frontier = engine._store_complete_frontier()
    ids = tuple(range(frontier + 1, through + 1))
    prep._cache[str(engine._store.db_path), "conv"] = [
        leaf_prep.PreparedLeaf(
            "S", "conv", frontier, ids,
            leaf_prep.committed_coverage_digest(engine._store.connection, ids),
            leaf_prep.route_fingerprint(engine._config), SUMMARY, 1, "stub", 250, 12,
        ),
    ]
    return prep


def _observe_publications(engine, monkeypatch):
    published = []
    publish = engine._publish_leaf_node

    def observe(node, **kwargs):
        excluded = set(kwargs["publication_excluded_store_ids"])
        proofs = {copy: source for copy, source in engine._store_complete_copy_exclusion_proofs.items()
                  if copy in excluded}
        result = publish(node, **kwargs)
        published.append((tuple(node.source_ids), proofs))
        return result

    monkeypatch.setattr(engine, "_publish_leaf_node", observe)
    return published


def _shape(row, content=None):
    calls = row.get("tool_calls") or []
    if isinstance(calls, str):
        calls = json.loads(calls)
    return (
        row["role"], row["content"] if content is None else content,
        row.get("tool_call_id") or "", row.get("tool_name") or row.get("name") or "",
        json.dumps(calls, sort_keys=True),
    )


def _missing(engine, rows, output, published, composites=(), *, above=0):
    """Count surviving payloads by occurrence. Excluded copies require a publication proof."""
    by_id = {row["store_id"]: row for row in rows}
    accounted = Counter(sid for sources, copies in published for sid in (*sources, *copies))
    assert all(count == 1 for count in accounted.values()), accounted
    parts_by_shape = {_shape(merged): parts for merged, parts in composites}
    retained = Counter()
    for row in output:
        remainder = engine._generated_context_carrier_remainder(row)
        content = row["content"] if remainder is None else remainder
        parts = parts_by_shape.get(_shape(row, content))
        if parts is None:
            retained[_shape(row, content)] += 1
        else:
            retained.update(map(_shape, parts))

    missing = []
    for sid, row in by_id.items():
        if sid <= above or sid in accounted:
            continue
        shape = _shape(row)
        if retained[shape]:
            retained[shape] -= 1
        else:
            missing.append(sid)
    return missing


def _covers_or_retains_twins(engine, rows, output, published, composites, twins):
    by_id = {row["store_id"]: row for row in rows}
    sources = {sid for covered, _ in published for sid in covered}
    missing = _missing(engine, rows, output, published, composites)
    # A fixture twin may still have the identical bound occurrence in the list
    # or already covered. Publication must eventually have its own proof.
    for copy, bound in twins.items():
        assert _shape(by_id[copy]) == _shape(by_id[bound])
        if copy in missing and (bound in sources or bound not in missing):
            missing.remove(copy)
    return missing


def _barrier_view(twins):
    head = [_message(i, 460, "assistant" if i % 2 else "user") for i in range(4)]
    echo = _message(4, 17, "assistant")
    rest = [_message(i, 62) for i in range(5, 12)]
    retained = [_message(i, 12, "assistant" if i % 2 else "user") for i in range(12, 30)]
    call = _message(30, 0, "assistant", tool_calls=[
        {"id": "lookup", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
    ])
    result = _message(31, 14, "tool", tool_call_id="lookup")
    history = [*head, echo, *rest, *retained, call, result]
    copies = [{k: v for k, v in row.items() if k not in ("message_uid", "timestamp")} for row in (call, result)]
    prompts = [_message(34, 2600), _message(35, 40)]
    backlog = [_message(i, 90, "assistant" if i % 2 else "user") for i in range(36, 82)]
    composite = _m("user", "\n\n".join(row["content"] for row in prompts), prompts[0]["timestamp"])
    return [*history, *copies] if twins else history, history, prompts, backlog, composite


@pytest.mark.parametrize("with_twins", [True, False], ids=["barrier-twins", "barrier"])
def test_barrier_summarizes_and_eventually_publishes_both_prompts(tmp_path, monkeypatch, caplog, uid_mode, with_twins):
    _home(tmp_path)
    summary_inputs = _observe_summary_inputs(monkeypatch)
    prep = leaf_prep._LeafPrep()
    monkeypatch.setattr(leaf_prep, "_LEAF_PREP", prep)
    seed, history, prompts, backlog, composite = _barrier_view(with_twins)
    with _session(tmp_path, budget=720, sweep=False) as warm:
        warm.ingest(deepcopy(seed))

    with _session(tmp_path, budget=720, sweep=False) as cold, caplog.at_level(logging.INFO):
        assert cold._ingest_cursor_needs_reconcile and cold._ingest_cursor == 0
        cold.ingest(deepcopy(history))
        assert cold._ingest_cursor == len(history)
        ingested = [*history, *prompts, *backlog]
        cold.ingest(deepcopy(ingested))
        view = [*history[:12], composite, *history[12:], *backlog]
        rows = _rows(cold)
        prompt_ids = [row["store_id"] for row in rows if row["content"] in {p["content"] for p in prompts}]
        assert prompt_ids == ([35, 36] if with_twins else [33, 34])
        assert len(view) == 79
        old_frontier = cold._store_complete_frontier()
        assert old_frontier == 0
        cold.last_prompt_tokens = PROMPT
        cold._prepare_leaves_after_turn(ingested)
        assert prep.wait_idle(10)
        chain = prep.ready_chain(cold._store.db_path, "conv", old_frontier)
        assert len(chain) == 4, prep.status()

        published = _observe_publications(cold, monkeypatch)
        output = cold.compress(view, current_tokens=PROMPT)
        assert _rows(cold) == rows
        assert cold._last_compression_status == "compacted"
        # Exit assembly merges the narration directly before the retained tool call.
        narration, call = history[-3:-1]
        emission = dict(call, content="\n".join(row["content"].strip() for row in (narration, call)))
        composites = [(composite, prompts), (emission, [narration, call])]
        twins = {33: 31, 34: 32} if with_twins else {}
        missing = _covers_or_retains_twins(cold, rows, output, published, composites, twins)
        composite_returned = any(composite["content"] in row["content"] for row in output)
        assert not missing, (missing, composite_returned, prompt_ids, published)
        assert prep.counters["promoted"] == 0, (composite_returned, prompt_ids, published)
        assert prep.counters["rejected_host_unit_split"] == len(chain)
        assert "reason=host_unit_split" in caplog.text
        assert published == [(tuple(range(1, 13)), {})]
        assert not prep.has_cached_leaf(cold._store.db_path, "conv", None)

        pass_two_summary_start = len(summary_inputs)
        cold.note_turn_complete()
        output = cold.compress(output, current_tokens=PROMPT)
        assert _rows(cold) == rows
        assert not any(composite["content"] in row["content"] for row in output)
        assert any(
            all(prompt["content"] in summary_input for prompt in prompts)
            for summary_input in summary_inputs[pass_two_summary_start:]
        )
        missing = set(_missing(cold, rows, output, published, composites, above=old_frontier))
        published_ids = {sid for covered, copies in published for sid in (*covered, *copies)}
        # A twin's identical payload can still be in the view through its bound row.
        retained_twins = {copy for copy, bound in twins.items()
                          if bound > old_frontier and bound not in missing | published_ids}
        unaccounted = missing.difference(prompt_ids, retained_twins)
        assert not unaccounted, (sorted(unaccounted), published)

        # The foreground can read the merged prompts before claiming their stored rows.
        frontier = cold._store_complete_frontier()
        for _ in range(8):
            if frontier >= max(prompt_ids):
                break
            cold.note_turn_complete()
            output = cold.compress(output, current_tokens=PROMPT)
            frontier = cold._store_complete_frontier()
        assert frontier >= max(prompt_ids), (frontier, prompt_ids, published)

        sources = {sid for covered, _ in published for sid in covered}
        proofs = {sid: proof for _, copies in published for sid, proof in copies.items()}
        uncovered = [row["store_id"] for row in rows if row["store_id"] <= frontier
                     and row["store_id"] not in sources and row["store_id"] not in proofs]
        assert not uncovered, (uncovered, frontier, published)
        assert sources.issuperset(prompt_ids), (prompt_ids, sources)
        assert proofs == twins, (proofs, twins, published)
        # _missing also rejects repeated publication of any source or proven copy ID.
        missing = _missing(cold, rows, output, published, composites)
        assert not missing, (missing, published)


def _reconciled(engine, monkeypatch, stored):
    engine.ingest(deepcopy(stored))
    monkeypatch.setattr(engine, "_ingest_messages", lambda messages, **kwargs: messages)
    return _rows(engine)


def _omit_mapping(engine, monkeypatch, row):
    mapper = engine._get_store_id_map_for_messages

    def without_row(messages, *args, **kwargs):
        mapped = mapper(messages, *args, **kwargs)
        mapped.pop(id(row), None)
        return mapped

    monkeypatch.setattr(engine, "_get_store_id_map_for_messages", without_row)


def _observe_matches(engine, monkeypatch):
    match = engine._match_prepared_leaf
    observations = []

    def observe(candidate, *args, **kwargs):
        mapped = engine._compress_run.store_ids_by_message_id
        tried = []

        def observe_consumption(chunk, *a, **k):
            result = consumption(chunk, *a, **k)
            tried.append((len(chunk), result))
            return result

        consumption = engine._prepared_chunk_consumption
        with monkeypatch.context() as patch:
            patch.setattr(engine, "_prepared_chunk_consumption", observe_consumption)
            result = match(candidate, *args, **kwargs)
        if tried:
            observations.append((
                tuple(mapped.get(id(row)) for row in candidate), tried,
                None if result is None else len(result[1]),
            ))
        return result

    monkeypatch.setattr(engine, "_match_prepared_leaf", observe)
    return observations


def test_unmapped_row_after_prepared_range_survives(tmp_path, monkeypatch, uid_mode):
    _home(tmp_path)
    stored = [_message(i, 9_300 if i < 2 else 100) for i in range(7)]
    first, second, unmapped, *tail = stored
    # Pass a reconciled row with no mapping or stamp, as the matcher receives it.
    row = {"role": "user", "content": unmapped["content"]}
    view = [first, second, row, *tail]
    with _session(tmp_path) as engine:
        rows = _reconciled(engine, monkeypatch, stored)
        _omit_mapping(engine, monkeypatch, row)
        prep = _prepare(engine, monkeypatch, 2)
        matches = _observe_matches(engine, monkeypatch)
        published = _observe_publications(engine, monkeypatch)
        output = engine.compress(view, current_tokens=PROMPT)
        missing = _missing(engine, rows, output, published)
        assert 3 not in missing, (missing, matches, published)
        assert matches[0] == ((1, 2, None, 4, 5), [(3, None), (2, ([1, 2], [1, 2]))], 2)
        assert prep.counters["promoted"] == 1


def _composite(engine, rows, *ids):
    parts = [rows[sid - 1] for sid in ids]
    stamp = parts[0]["observed_at"]
    assert engine._store.add_message_relations([[
        (ids[0], "composite", part["store_id"], i, stamp) for i, part in enumerate(parts)
    ]]) == len(parts)
    return _m("user", "\n\n".join(row["content"] for row in parts), stamp), parts


def _map_head(engine, monkeypatch, composite, sid):
    mapper = engine._get_store_id_map_for_messages

    def map_composite(messages, *args, **kwargs):
        mapped = mapper(messages, *args, **kwargs)
        if any(row is composite for row in messages):
            mapped[id(composite)] = sid
        return mapped

    monkeypatch.setattr(engine, "_get_store_id_map_for_messages", map_composite)


@pytest.mark.parametrize("mapped", [False, True], ids=["T3-unmapped", "T4-mapped"])
def test_partial_prompt_witness_rejects_prepared_leaf(tmp_path, monkeypatch, uid_mode, mapped):
    _home(tmp_path)
    summary_inputs = _observe_summary_inputs(monkeypatch)
    stored = [_message(i, 2_600 if i == 4 else 100) for i in range(9)]
    with _session(tmp_path, sweep=True) as engine:
        rows = _reconciled(engine, monkeypatch, stored)
        composite, parts = _composite(engine, rows, 2, 5)
        if mapped:
            composite["message_uid"] = stored[1]["message_uid"]
            # Use the mapped-head premise from the packet's reference cell.
            _map_head(engine, monkeypatch, composite, 2)
        view = [stored[0], composite, stored[3], stored[2], *stored[5:]]
        prep = _prepare(engine, monkeypatch, 2)
        matches = _observe_matches(engine, monkeypatch)
        published = _observe_publications(engine, monkeypatch)
        removing_inputs = []
        advance = engine._advance_after_leaf

        def observe_advance(state, leaf, sweep_step_done):
            if any(row is composite for row in leaf.source_lookup_chunk):
                assert leaf.prepared is None
                removing_inputs.extend(summary_inputs)
            summary_inputs.clear()
            return advance(state, leaf, sweep_step_done)

        monkeypatch.setattr(engine, "_advance_after_leaf", observe_advance)
        output = engine.compress(view, current_tokens=PROMPT)
        visible = any(composite["content"] in row["content"] for row in output)
        missing = _missing(engine, rows, output, published, [(composite, parts)])
        assert prep.counters["promoted"] == 0, (matches, published, visible, missing)
        assert prep.counters["rejected_host_unit_split"] == 1
        assert not visible
        assert any(composite["content"] in prompt for prompt in removing_inputs), removing_inputs
        print("after prepared rejection:", matches, published, visible, missing)


def test_partial_assistant_merge_with_absorbed_uid(tmp_path, monkeypatch, uid_mode):
    _home(tmp_path)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    stored = [_message(i, role="assistant" if i in (1, 4) else "user") for i in range(9)]
    if uid_mode is None:
        for row in stored:
            row.pop("message_uid")
    with _session(tmp_path) as engine:
        rows = _reconciled(engine, monkeypatch, stored)
        view = engine._sanitize_active_context_messages([
            stored[0], stored[1], stored[4], stored[3], stored[2], *stored[5:],
        ])
        assistant = view[1]
        if uid_mode == "on":
            assert assistant["message_uid"] == stored[1]["message_uid"]
            assert assistant["_absorbed_message_uids"] == [stored[4]["message_uid"]]
        else:
            assert all("message_uid" not in row and "_absorbed_message_uids" not in row for row in view)
        assert assistant["content"] == "\n".join(stored[index]["content"].strip() for index in (1, 4))
        prep = _prepare(engine, monkeypatch, 2)
        matches = _observe_matches(engine, monkeypatch)
        published = _observe_publications(engine, monkeypatch)
        output = engine.compress(view, current_tokens=PROMPT)
        missing = _missing(engine, rows, output, published, [(assistant, [stored[1], stored[4]])])
        print("assistant merge:", prep.status(), matches, published, missing)
        assert prep.counters["promoted"] == 0
        assert prep.counters["rejected_host_unit_split"] == 1
        assert 5 in {sid for sources, _ in published for sid in sources}
        assert 5 not in missing, (matches, published, missing)


@pytest.mark.parametrize("merged", [True, False], ids=["merged-uid-prompt", "in-order"])
def test_fully_represented_rows_still_promote(tmp_path, monkeypatch, uid_mode, merged):
    _home(tmp_path)
    stored = [_message(i) for i in range(8)]
    with _session(tmp_path) as engine:
        rows = _reconciled(engine, monkeypatch, stored)
        composites = []
        if merged:
            composite, parts = _composite(engine, rows, 2, 3)
            composite["message_uid"] = stored[1]["message_uid"]
            view = [stored[0], composite, *stored[3:]]
            composites = [(composite, parts)]
        else:
            view = stored
        prep = _prepare(engine, monkeypatch, 3)
        matches = _observe_matches(engine, monkeypatch)
        published = _observe_publications(engine, monkeypatch)
        output = engine.compress(view, current_tokens=PROMPT)
        assert prep.counters["promoted"] == 1, (matches, published, prep.status())
        assert published[0] == ((1, 2, 3), {})
        assert not _missing(engine, rows, output, published, composites)


def _payload_marker(engine, row):
    externalized = externalize.maybe_externalize_payload(
        row["content"], role=row["role"], session_id="S", config=engine._config,
        hermes_home=engine._hermes_home, force=True,
    )
    assert externalized is not None
    return externalized["placeholder"]


@pytest.fixture(params=["mark-is-the-file", "mark-is-a-quote"])
def quoted(request, monkeypatch):
    """The guard in both readings of a message that only quotes a mark. Until #2989 the replay identity put the file in its
    place, so the map could hand such a message to a row that is not its own; the guard must stop that whatever the map says.
    Now the message is itself (True): it gets no foreign row in the first place, and the piece is refused all the same."""
    if request.param == "mark-is-the-file":
        monkeypatch.setattr(reconcile, "_mark_stands_alone", lambda content: True)
    return request.param == "mark-is-a-quote"


@pytest.mark.parametrize("role, appended", [("user", True), ("user", False), ("assistant", True)],
                         ids=["merged-user", "marker-only", "merged-assistant"])
def test_prepared_payload_marker_must_account_for_appended_text(tmp_path, monkeypatch, uid_mode, role, appended, quoted):
    _run_prepared_payload_marker(tmp_path, monkeypatch, uid_mode, role, appended, quoted)


@pytest.mark.parametrize("role, appended", [("user", True), ("user", False), ("assistant", True)],
                         ids=["merged-user", "marker-only", "merged-assistant"])
def test_prepared_payload_marker_with_anchoring_off(tmp_path, monkeypatch, uid_mode, role, appended, quoted):
    monkeypatch.setenv("LCM_IDENTITY_ANCHOR", "off")
    _run_prepared_payload_marker(tmp_path, monkeypatch, uid_mode, role, appended, quoted)


def _run_prepared_payload_marker(tmp_path, monkeypatch, uid_mode, role, appended, quoted):
    _home(tmp_path)
    stored = [_message(i, 1_200 if i == 4 else 100, role if i in (1, 4) else "user") for i in range(9)]
    if uid_mode is None:
        for row in stored:
            row.pop("message_uid")
    with _session(tmp_path, large_output_externalization_enabled=True,
                  large_output_externalization_threshold_chars=50_000) as engine:
        rows = _reconciled(engine, monkeypatch, stored)
        marker = _payload_marker(engine, stored[1])
        first = dict(stored[1], content=f" \n{marker}\t ")
        merged = dict(first, content=marker + ("\n\n" if role == "user" else "\n") + stored[4]["content"])
        view = ([stored[0], merged, stored[3], stored[2], *stored[5:]] if appended
                else [stored[0], first, *stored[2:]])
        own = quoted and appended  # the marker with text behind it is a message of its own
        assert (engine._message_replay_identity(view[1]) == engine._message_replay_identity(stored[1])) is not own
        assert (engine._get_store_id_map_for_messages(view).get(id(view[1])) == 2) is not own
        prep = _prepare(engine, monkeypatch, 2)
        matches = _observe_matches(engine, monkeypatch)
        published = _observe_publications(engine, monkeypatch)
        output = engine.compress(view, current_tokens=PROMPT)
        retained = any(stored[4]["content"] in row["content"] for row in output)
        missing = _missing(engine, rows, output, published, [(merged, [stored[1], stored[4]])])
        if retained and 5 in missing:
            missing.remove(5)  # The exit view can still carry the full appended text in a rewritten row.
        print("payload marker:", matches, published, retained, missing)
        if appended:
            assert prep.counters["promoted"] == 0, (matches, published, retained, missing)
            assert prep.counters["rejected_host_unit_split"] == 1
        else:
            assert prep.counters["promoted"] == 1, (matches, published)
            assert published[0] == ((1, 2), {})
        assert not missing, (matches, published, missing)


@pytest.mark.parametrize("opener", ["Externalized tool output", "Externalized payload",
                                    "GC'd externalized tool output", "GC'd externalized payload"])
def test_placeholder_with_another_opener_contains_other_text(opener):
    marker = externalize._build_externalized_placeholder({"kind": "raw_payload", "ref": "fixture.json"})
    content = f"[{opener}: unavailable] Keep this instruction. {marker}"
    assert externalize.extract_externalized_ref(content) == "fixture.json"
    assert externalize.has_embedded_externalized_placeholder(content)


@pytest.mark.parametrize("whitespace", [False, True], ids=["bare", "whitespace"])
def test_placeholder_builders_and_legacy_literals_are_marker_only(whitespace):
    build = externalize._build_externalized_placeholder
    gc = externalize.build_transcript_gc_placeholder
    tool = {"kind": "tool_result", "ref": "fixture.json"}
    raw = {"kind": "raw_payload", "role": "user", "ref": "fixture.json"}
    media = {"kind": "media_payload", "role": "user", "ref": "fixture.json"}
    preview = "[brackets] ref=bare.json\n[Externalized payload: kind=raw_payload; ref=forged.json]"
    raw_preview = build(raw, content=preview)
    media_preview = build(media, content=json.dumps([{"type": "text", "text": "media caption"}]))
    assert 'preview="' in raw_preview and "forged.json" in raw_preview
    assert 'preview="media caption"' in media_preview
    markers = [
        build(tool), build(tool, content="tool result"), build(raw, content="raw text"), raw_preview,
        build(raw), media_preview, gc(tool), gc(raw),
        "[Externalized tool output: tool_call_id=call_1; chars=1200; bytes=1200; ref=tool.json]",
        "[Externalized payload: kind=raw_payload; role=assistant; chars=1200; bytes=1200; ref=raw.json]",
        "[GC'd externalized tool output: tool_call_id=call_1; chars=1200; ref=tool-gc.json]",
        "[GC'd externalized payload: kind=raw_payload; role=assistant; chars=1200; ref=raw-gc.json]",
    ]
    for marker in markers:
        content = f" \n{marker}\t " if whitespace else marker
        assert externalize.is_externalized_placeholder(content), marker
        assert externalize.extract_externalized_ref(content), marker
        assert not externalize.has_embedded_externalized_placeholder(content), marker


@pytest.mark.parametrize("extra_part", [None, {"type": "text", "text": "Keep this instruction."},
                                       {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}],
                         ids=["marker-only", "extra-text", "extra-image"])
def test_prepared_structured_payload_marker(tmp_path, monkeypatch, uid_mode, extra_part, quoted):
    _home(tmp_path)
    stored = [_message(i) for i in range(9)]
    if uid_mode is None:
        for row in stored:
            row.pop("message_uid")
    with _session(tmp_path, large_output_externalization_enabled=True,
                  large_output_externalization_threshold_chars=50_000) as engine:
        _reconciled(engine, monkeypatch, stored)
        marker = _payload_marker(engine, stored[1])
        parts = [{"type": "text", "text": marker}]
        if extra_part is not None:
            parts.append(extra_part)
        host_row = dict(stored[1], content=parts)
        own = quoted and extra_part is not None
        assert (engine._message_replay_identity(host_row) == engine._message_replay_identity(stored[1])) is not own
        prep = _prepare(engine, monkeypatch, 2)
        matches = _observe_matches(engine, monkeypatch)
        published = _observe_publications(engine, monkeypatch)
        engine.compress([stored[0], host_row, *stored[2:]], current_tokens=PROMPT)
        print("structured marker:", matches, published, prep.counters)
        assert matches[0][0][:2] == ((1, None) if own else (1, 2)), matches
        if extra_part is None:
            assert prep.counters["promoted"] == 1, (matches, published)
            assert published[0] == ((1, 2), {})
        else:
            assert prep.counters["promoted"] == 0, (matches, published)
            assert prep.counters["rejected_host_unit_split"] == 1


def _split_marker_before_ref(marker, appended):
    head, ref = marker.rsplit("; ref=", 1)
    return [{"type": "text", "text": head}, {"type": "text", "text": f"; ref={ref} {appended}"}]


_MARKER_HEAD = "[Externalized payload: kind=raw_payload"
_MARKER_REF = "fixture.json"
_MARKER = f"{_MARKER_HEAD}; ref={_MARKER_REF}]"
_APPENDED = "Keep this instruction."


@pytest.mark.parametrize(
    "content, replay_ref, embedded",
    [
        pytest.param(_MARKER, _MARKER_REF, False, id="string-only"),
        pytest.param(f"{_MARKER} {_APPENDED}", _MARKER_REF, True, id="string-with-text"),
        pytest.param([{"type": "text", "text": _MARKER}], _MARKER_REF, False, id="text-part-only"),
        pytest.param([_MARKER], _MARKER_REF, False, id="bare-string-list"),
        pytest.param(_split_marker_before_ref(_MARKER, _APPENDED), _MARKER_REF, True, id="split-before-ref"),
        pytest.param([{"type": "output_text", "text": _MARKER, "extra": _APPENDED}],
                     _MARKER_REF, True, id="output-text-extra-field"),
        pytest.param([{"type": "text", "text": f"{_MARKER_HEAD};"},
                      {"type": "text", "text": f"ref={_MARKER_REF}] {_APPENDED}"}],
                     None, False, id="split-after-semicolon"),
        pytest.param([{"type": "text", "text": _MARKER}, {"type": "text", "text": _APPENDED}],
                     _MARKER_REF, True, id="marker-part-then-text"),
    ],
)
def test_payload_marker_guard_follows_replay_text(content, replay_ref, embedded):
    assert externalize.extract_externalized_ref(normalize_content_value(content)) == replay_ref
    assert _has_embedded_payload_marker(content) is embedded


@pytest.mark.parametrize("source", [1, 4], ids=["other-row-inside", "other-row-outside"])
@pytest.mark.parametrize("role", ["user", "assistant", "tool"])
def test_a_message_that_quotes_the_marker_of_another_row(tmp_path, monkeypatch, uid_mode, role, source):
    """The stored row holds the quote letter for letter: nothing is hidden, though the replay identity is the other row's text."""
    _home(tmp_path)
    stored = [_message(i) for i in range(9)]
    if role == "tool":
        stored[1] = _message(1, role="assistant", tool_calls=[
            {"id": "log", "type": "function", "function": {"name": "log", "arguments": "{}"}}])
    with _session(tmp_path, large_output_externalization_enabled=True,
                  large_output_externalization_threshold_chars=50_000) as engine:
        marker = _payload_marker(engine, stored[source])
        extra = {"tool_call_id": "log", "tool_name": "log"} if role == "tool" else {}
        stored[2] = dict(_message(2, role=role, **extra), content=f"the log says {marker} there")
        if uid_mode is None:
            for row in stored:
                row.pop("message_uid")
        rows = _reconciled(engine, monkeypatch, stored)
        prep = _prepare(engine, monkeypatch, 3)
        matches = _observe_matches(engine, monkeypatch)
        published = _observe_publications(engine, monkeypatch)
        output = engine.compress(stored, current_tokens=PROMPT)
        assert rows[2]["content"] == stored[2]["content"]
        assert not _missing(engine, rows, output, published), (matches, published)
        assert prep.counters["promoted"] == 1, (matches, published, prep.status())
        assert published[0] == ((1, 2, 3), {})


def test_a_changed_quote_is_still_refused(tmp_path, monkeypatch, uid_mode):
    _home(tmp_path)
    stored = [_message(i) for i in range(9)]
    with _session(tmp_path, large_output_externalization_enabled=True,
                  large_output_externalization_threshold_chars=50_000) as engine:
        marker = _payload_marker(engine, stored[4])
        stored[1] = dict(stored[1], content=f"the log says {marker} there")
        rows = _reconciled(engine, monkeypatch, stored)
        shown = dict(stored[1], content=f"the log says {marker} there, and {_APPENDED}")
        prep = _prepare(engine, monkeypatch, 2)
        published = _observe_publications(engine, monkeypatch)
        output = engine.compress([stored[0], shown, *stored[2:]], current_tokens=PROMPT)
        assert prep.counters["promoted"] == 0, published
        assert any(_APPENDED in row["content"] for row in output) or not published or 2 not in published[0][0], (rows, published)


@pytest.mark.parametrize("quotes", [True, False], ids=["quoted-marker", "plain"])
def test_our_own_summary_with_a_marker_in_front_of_a_message(tmp_path, monkeypatch, uid_mode, quotes):
    """Hermes joins the next message to our summary message. A marker that a summary quotes is no payload of that message."""
    if quotes:
        monkeypatch.setitem(globals(), "SUMMARY", f"The log shows {_MARKER} there.\nExpand for details about: turns")
    _home(tmp_path)
    stored = [_message(i) for i in range(12)]
    if uid_mode is None:
        for row in stored:
            row.pop("message_uid")
    with _session(tmp_path) as engine:
        engine.ingest(deepcopy(stored[:4]))
        _prepare(engine, monkeypatch, 2)
        shown = engine.compress(stored[:4], current_tokens=PROMPT)
        assert engine._store_complete_frontier() == 2
        engine.note_turn_complete()
        rows = _reconciled(engine, monkeypatch, stored)
        head = next(row["content"] for row in shown if engine._verified_lcm_summary_prefix_end(row["content"]))
        head = head[:engine._verified_lcm_summary_prefix_end(head)]
        joined = dict(stored[2], content=f"{head}\n\n{stored[2]['content']}")
        assert engine._generated_context_carrier_remainder(joined) == stored[2]["content"]
        assert _has_embedded_payload_marker(joined["content"]) is quotes
        prep = _prepare(engine, monkeypatch, 4)
        matches = _observe_matches(engine, monkeypatch)
        published = _observe_publications(engine, monkeypatch)
        output = engine.compress([joined, *stored[3:]], current_tokens=PROMPT)
        assert prep.counters["promoted"] == 1, (matches, published, prep.status())
        assert published[0] == ((3, 4), {})
        assert not _missing(engine, rows, output, published, above=2)


@pytest.mark.parametrize("ids", ["off", "shadow", "on"])
@pytest.mark.parametrize("inside", [True, False], ids=["question-inside", "question-outside"])
@pytest.mark.parametrize("shown", [True, False], ids=["paste-shown", "paste-gone"])
@pytest.mark.parametrize("stamp", ["question", "paste", "none"])
def test_our_summary_quotes_the_marker_of_a_paste_in_front_of_a_question(tmp_path, monkeypatch, ids, inside, shown, stamp, quoted):
    """The replay identity puts the paste, a source of the piece, in place of our summary and the question behind it. The
    piece has not read the question, so it may not take it out of the list."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", ids)
    _home(tmp_path)
    stored = [_message(i) for i in range(12)]
    stored[2] = _message(2, 1_200)  # the paste: store row 3, the first row of the piece
    with _session(tmp_path, large_output_externalization_enabled=True,
                  large_output_externalization_threshold_chars=50_000) as engine:
        marker = _payload_marker(engine, stored[2])
        monkeypatch.setitem(globals(), "SUMMARY", f"The log shows {marker} there.\nExpand for details about: turns")
        engine.ingest(deepcopy(stored[:4]))
        _prepare(engine, monkeypatch, 2)
        shown_first = engine.compress(stored[:4], current_tokens=PROMPT)
        assert engine._store_complete_frontier() == 2
        engine.note_turn_complete()
        _reconciled(engine, monkeypatch, stored)
        head = next(row["content"] for row in shown_first if engine._verified_lcm_summary_prefix_end(row["content"]))
        head = head[:engine._verified_lcm_summary_prefix_end(head)]
        question = stored[3 if inside else 6]
        joined = dict(question, content=f"{head}\n\n{question['content']}")
        if stamp != "question":
            joined["timestamp"] = stored[2]["timestamp"] if stamp == "paste" else None
        assert (engine._message_replay_identity(joined, strip_carrier=False)[1] == stored[2]["content"]) is not quoted
        assert engine._generated_context_carrier_remainder(joined) == question["content"]
        view = [joined, *(row for row in stored[2:] if row is not question and (shown or row is not stored[2]))]
        prep = _prepare(engine, monkeypatch, 4)
        published = _observe_publications(engine, monkeypatch)
        mapped = engine._get_store_id_map_for_messages(view)
        output = engine.compress(view, current_tokens=PROMPT)
        assert (mapped.get(id(joined)) == 3) is not (shown or quoted)  # the wrong row, where the paste itself is not in the list
        assert prep.counters["promoted"] == 0, (mapped.get(id(joined)), published)
        assert not any(sources == (3, 4) for sources, _copies in published), published
        read = {store_id for sources, copies in published for store_id in (*sources, *copies)}
        assert (4 if inside else 7) in read or any(question["content"] in str(row["content"]) for row in output), published


@pytest.mark.parametrize("ids", ["off", "shadow", "on"])
@pytest.mark.parametrize("held, used", [("quoted", False), ("alone behind a blank", False), ("another role's", False), ("alone", True)],
                         ids=["quoted", "behind-a-blank", "of-another-role", "alone"])
def test_a_paste_behind_our_summary_and_a_stored_row_that_names_its_file(tmp_path, monkeypatch, ids, held, used, quoted):
    """The list shows the pasted text; the mapped row holds the marker of its file. The leaf's worker read the paste only
    where the marker is the whole row, and of a file of the same role. Everywhere else it read a few words about it."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", ids)
    _home(tmp_path)
    stored = [_message(i) for i in range(12)]
    paste = "row 6 " + "x" * 600 + " Remember to lock the shed. " + "x" * 600
    stored[6 if not used else 2]["content"] = paste
    with _session(tmp_path, large_output_externalization_enabled=True,
                  large_output_externalization_threshold_chars=50_000) as engine:
        marker = _payload_marker(engine, {"content": paste, "role": "assistant" if held == "another role's" else "user"})
        monkeypatch.setitem(globals(), "SUMMARY", f"The log shows {marker} there.\nExpand for details about: turns")
        engine.ingest(deepcopy(stored[:4]))
        _prepare(engine, monkeypatch, 2)
        shown = engine.compress(stored[:4], current_tokens=PROMPT)
        assert engine._store_complete_frontier() == 2
        engine.note_turn_complete()
        _reconciled(engine, monkeypatch, stored)
        engine._store.connection.execute("UPDATE messages SET content = ? WHERE store_id = 3", (
            {"quoted": f"The log says {marker} there", "alone behind a blank": f" {marker}"}.get(held, marker),))
        engine._store.connection.commit()
        head = next(row["content"] for row in shown if engine._verified_lcm_summary_prefix_end(row["content"]))
        head = head[:engine._verified_lcm_summary_prefix_end(head)]
        source = stored[2 if used else 6]
        joined = dict(source, content=f"{head}\n\n{paste}")
        view = [joined, *(row for row in stored[3:] if row is not source)]
        prompts = _observe_summary_inputs(monkeypatch)
        prep = _prepare(engine, monkeypatch, 4)
        published = _observe_publications(engine, monkeypatch)
        mapped = engine._get_store_id_map_for_messages(view)
        output = engine.compress(view, current_tokens=PROMPT)
        # The file's text found a row, with Hermes' id the paste's own. Read as itself, the joined message has none.
        assert mapped.get(id(joined)) == (3 if used else None if quoted else 7 if ids == "on" else 3)
        assert prep.counters["promoted"] == used, published
        assert used or any("lock the shed" in text for text in [*prompts, *(str(row["content"]) for row in output)]), published


@pytest.mark.parametrize("shape", ["split-before-ref", "bare-string-list", "output-text-extra-field"])
def test_prepared_structured_payload_marker_replay_shapes(tmp_path, monkeypatch, uid_mode, shape, quoted):
    _home(tmp_path)
    stored = [_message(i, 1_200 if i == 4 else 100) for i in range(9)]
    if uid_mode is None:
        for row in stored:
            row.pop("message_uid")
    with _session(tmp_path, sweep=shape == "split-before-ref", large_output_externalization_enabled=True,
                  large_output_externalization_threshold_chars=50_000) as engine:
        rows = _reconciled(engine, monkeypatch, stored)
        marker = _payload_marker(engine, stored[1])
        appended = stored[4]["content"]
        if shape == "bare-string-list":
            content = [marker]
        elif shape == "split-before-ref":
            content = _split_marker_before_ref(marker, appended)
        else:
            content = [{"type": "output_text", "text": marker, "extra": appended}]
        host_row = dict(stored[1], content=content)
        view = ([stored[0], host_row, *stored[2:]] if shape == "bare-string-list"
                else [stored[0], host_row, stored[3], stored[2], *stored[5:]])
        own = quoted and shape != "bare-string-list"
        assert (engine._message_replay_identity(host_row) == engine._message_replay_identity(stored[1])) is not own
        prep = _prepare(engine, monkeypatch, 2)
        matches = _observe_matches(engine, monkeypatch)
        published = _observe_publications(engine, monkeypatch)
        output = engine.compress(view, current_tokens=PROMPT)
        assert matches[0][0][:2] == ((1, None) if own else (1, 2)), matches
        retained = any(appended in (normalize_content_value(row["content"]) or "") for row in output)
        # Compare structured output and committed rows using the same serialized content.
        normalized_output = [dict(row, content=normalize_content_value(row["content"])) for row in output]
        missing = _missing(engine, rows, normalized_output, published)
        if retained and 5 in missing:
            missing.remove(5)
        if shape == "bare-string-list":
            assert prep.counters["promoted"] == 1, (matches, published)
            assert published[0] == ((1, 2), {})
        else:
            assert prep.counters["promoted"] == 0, (matches, published, retained, missing)
            assert prep.counters["rejected_host_unit_split"] == 1
        if shape == "split-before-ref":
            assert not missing, (matches, published, missing)


def _observe_retained_escape_guard(engine, monkeypatch):
    seen = []
    represented = engine._prepared_rows_represented
    escape_covered = engine._retained_escape_covered_view

    def observe(removed, anchored, dependents, coverage, witnesses):
        hits = []

        def observe_escape(row):
            covered = escape_covered(row)
            hits.append((row["content"], covered))
            return covered

        with monkeypatch.context() as patch:
            patch.setattr(engine, "_retained_escape_covered_view", observe_escape)
            result = represented(removed, anchored, dependents, coverage, witnesses)
        seen.append((tuple(coverage), tuple(hits), result))
        return result

    monkeypatch.setattr(engine, "_prepared_rows_represented", observe)
    return seen


def test_prepared_payload_marker_cannot_use_retained_escape(tmp_path, monkeypatch, quoted):
    _home(tmp_path)
    stored = [_message(i) for i in range(9)]
    with _session(tmp_path, large_output_externalization_enabled=True,
                  large_output_externalization_threshold_chars=50_000) as engine:
        engine.ingest(deepcopy(stored[:4]))
        _prepare(engine, monkeypatch, 2)
        engine.compress(stored[:4], current_tokens=PROMPT)
        assert engine._store_complete_frontier() == 2
        engine.note_turn_complete()
        _reconciled(engine, monkeypatch, stored)
        engine._record_retained_escape([(2, "user", "shown")])
        marker = _payload_marker(engine, stored[1])
        merged = {"role": "user", "content": marker + "\n\n" + stored[4]["content"]}
        assert bool(engine._retained_escape_covered_view(merged)) is not quoted
        prep = _prepare(engine, monkeypatch, 4)
        matches = _observe_matches(engine, monkeypatch)
        escape_checks = _observe_retained_escape_guard(engine, monkeypatch)
        view = [stored[2], merged, stored[3], *stored[4:]]
        engine.compress(view, current_tokens=PROMPT)
        print("marker escape:", prep.status(), matches,
              [(coverage, [covered for _, covered in hits], represented)
               for coverage, hits, represented in escape_checks])
        assert prep.counters["promoted"] == 0, (matches, escape_checks)
        assert prep.counters["rejected_host_unit_split"] == 1
        assert escape_checks[0] == ((3, 4), (), False)


@pytest.mark.parametrize("host_ids", [False, True], ids=["host-without-ids", "host-with-ids"])
def test_prepared_leaf_over_retained_escape_rows(tmp_path, monkeypatch, caplog, host_ids):
    _home(tmp_path)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", host_ids)
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    seed, history, prompts, backlog, _ = _barrier_view(twins=True)
    replay = deepcopy(history)
    replay[0].pop("message_uid")
    replay[4]["message_uid"] = "restart-row-4"
    replay[4].pop("timestamp")
    replay.insert(0, _message(32, 3))
    view = [*replay[1:13], *prompts, *replay[13:], *backlog]
    with _session(tmp_path, budget=720) as warm:
        warm.ingest(deepcopy(seed))

    with _session(tmp_path, budget=720, sweep=True, depth_target_ratio=0.499975) as engine, caplog.at_level(logging.INFO):
        engine.ingest(deepcopy(replay))
        engine.ingest(deepcopy(view))
        prep = leaf_prep._LeafPrep()
        monkeypatch.setattr(leaf_prep, "_LEAF_PREP", prep)
        published = _observe_publications(engine, monkeypatch)
        first = engine.compress(view, current_tokens=PROMPT)
        frontier = engine._store_complete_frontier()
        escaped = [row for row in first if engine._retained_escape_covered_view(row)]
        assert frontier == 38
        assert len(escaped) == 13
        assert published[0] == (tuple(range(1, 6)), {})
        assert set(range(13, 33)).issubset(published[1][0])
        assert any("leaf includes 20 retained row(s) whole" in line for line in caplog.messages)
        engine.note_turn_complete()
        engine.last_prompt_tokens = PROMPT
        engine._prepare_leaves_after_turn(view)
        assert prep.wait_idle(10)
        chain = prep.ready_chain(engine._store.db_path, "conv", frontier)
        assert [leaf.covered_store_ids for leaf in chain] == [tuple(range(39, 63))]
        matches = _observe_matches(engine, monkeypatch)
        escape_checks = _observe_retained_escape_guard(engine, monkeypatch)
        second = engine.compress(first, current_tokens=PROMPT)
        narration, call = history[-3:-1]
        emission = "\n".join(row["content"].strip() for row in (narration, call))
        print("retained escape:", frontier, len(escaped), matches[0][1:], escape_checks, published[-1])
        if host_ids:  # Hermes' ids lead every row to its own stored row: the leaf holds them all and is used
            assert {check for check in escape_checks} == {(tuple(range(39, 63)), (), True)}
            assert matches[0][1:] == ([(24, (list(range(39, 63)), list(range(39, 63))))], 24)
            assert prep.counters["promoted"] == 1 and prep.counters["rejected_host_unit_split"] == 0
            assert published[-2:] == [(tuple(range(39, 63)), {}), (tuple(range(63, 83)), {})]
            assert len(second) == 3
        else:
            assert escape_checks == [(tuple(range(39, 63)), ((emission, False),), False)]
            assert matches[0][1:] == ([(26, None)], None)
            assert prep.counters["promoted"] == 0
            assert prep.counters["rejected_host_unit_split"] == 1
            assert published[-1] == (tuple(range(39, 62)), {})
            assert len(second) == 24
        # In both: every row is in the list or under a summary, itself or as the copy of one that is.
        held = {store_id for sources, copies in published for store_id in (*sources, *copies)}
        shown = "\n".join(str(row["content"]) for row in second)
        rows = engine._store.get_session_messages(engine._session_id, limit=999)
        assert not [row["store_id"] for row in rows if row["store_id"] not in held and str(row["content"]).strip() not in shown]


@pytest.mark.parametrize("shape", ["unmapped", "inside", "partly-inside", "outside"])
def test_generated_prepared_publication_preserves_rows(tmp_path, monkeypatch, uid_mode, shape):
    failures = []
    promotions = 0
    summary_inputs = _observe_summary_inputs(monkeypatch)
    for seed in range(25):  # 25 seeds × four shapes × two UID modes
        rng = random.Random(seed)
        path = tmp_path / str(seed)
        _home(path)
        through = rng.randint(3, 5)
        stored = [_message(i, rng.randint(2_500, 2_700) if i == through + 1 else rng.randint(55, 125))
                  for i in range(12)]
        if uid_mode is None:
            stored = [{k: v for k, v in row.items() if k != "message_uid"} for row in stored]
        with _session(path) as engine, monkeypatch.context() as patch:
            rows = _reconciled(engine, patch, stored)
            view = list(stored)
            composites = []
            if shape == "unmapped":
                row = {"role": "user", "content": f"Unmapped host payload {seed}"}
                view.insert(rng.randrange(1, through + 1), row)
            else:
                first, second = {
                    "inside": (rng.randrange(2, through), through),
                    "partly-inside": (2, through + 2),
                    "outside": (through + 2, through + 3),
                }[shape]
                row, parts = _composite(engine, rows, first, second)
                composites = [(row, parts)]
                view = [m for sid, m in enumerate(stored, 1) if sid not in (first, second)]
                position = first - 1 if first <= through else rng.randrange(1, through)
                view.insert(position, row)
            prep = _prepare(engine, patch, through)
            published = _observe_publications(engine, patch)
            summary_inputs.clear()
            output = engine.compress(view, current_tokens=PROMPT)
            if shape == "unmapped":
                assert any(row["content"] in message["content"] for message in output) or any(
                    row["content"] in prompt for prompt in summary_inputs
                ), (uid_mode, seed, published)
            if prep.counters["promoted"]:
                promotions += 1
                frontier = engine._store_complete_frontier()
                missing = _missing(engine, rows, output, published, composites, above=frontier)
                if missing:
                    failures.append((seed, frontier, missing))
    print("generated promotions:", uid_mode, shape, promotions)
    if shape == "inside":
        assert promotions > 0, (uid_mode, shape)
    assert not failures, (uid_mode, shape, failures)


def test_a_paste_that_looks_like_very_deep_json_is_refused_without_an_error(tmp_path):
    _home(tmp_path)
    deep = "[" * 100_000
    with _session(tmp_path, large_output_externalization_enabled=True,
                  large_output_externalization_threshold_chars=50_000) as engine:
        marker = _payload_marker(engine, {"content": deep, "role": "user"})
        engine.ingest([_message(0), _message(1)])
        engine._store.connection.execute("UPDATE messages SET content = ? WHERE store_id = 2", (marker,))
        engine._store.connection.commit()
        assert engine._text_prepared_from(engine._store.get(2)) == deep
        assert engine._marker_text_is_represented({"role": "user", "content": deep + "!"}, 2, {2}) is False
