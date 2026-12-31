"""Publish real compactions and replay their returned host lists against synthetic stores."""

from copy import deepcopy
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hermes_lcm import engine, escalation, leaf_prep, summary_stamps
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import CondensationPublicationRejected, SummaryNode
from hermes_lcm.tokens import count_tokens
from tests.test_787_slice1_background_leaf_prep import _crossing_view, _engine, _turn_end
from tests.test_issue_628_summary_circuit import _engine as _small_engine
from tests.test_issue_628_summary_circuit import _open_circuit

EPOCH = 1795503900  # 2026-11-24 07:05 UTC
LEAF = "Historical observation about a synthetic test conversation. " * 4
HINT = "\nExpand for details about: synthetic turns"
MERGE = "The two earlier accounts covered synthetic turns."
SMALL_VIEW = [
    {"role": "system", "content": "system prompt"},
    *[
        {"role": role, "content": f"{label} {i} " + "alpha beta gamma delta " * 12,
         "timestamp": EPOCH + 60 * i}
        for i in range(6)
        for role, label in (("user", "question"), ("assistant", "reply"))
    ],
]


def _compress(instance, view):
    return instance.compress(view, current_tokens=instance.threshold_tokens + 1)


def _row_count(instance):
    return instance._store.connection.execute("SELECT COUNT(*) FROM messages").fetchone()[0]


def _nodes(instance):
    return sorted(instance._dag.get_session_nodes("S"), key=lambda node: node.node_id)


def _assert_replay(instance, view, expected_node):
    assert any(expected_node in instance._verified_lcm_summary_prefix(row.get("content") or "")[1]
               for row in view)
    instance.ingest(deepcopy(view))


def _stored_row_signature(instance):
    rows = instance._store.connection.execute("SELECT store_id, role, content FROM messages ORDER BY store_id").fetchall()
    return len(rows), [row[0] for row in rows], rows[-1][1], rows[-1][2].splitlines()[0]


@pytest.mark.parametrize("stamps_on", [False, True])
@pytest.mark.parametrize("path", ["foreground", "prepared-leaf", "merge", "prepared-merge"])
def test_compress_replay_warm_and_cold(tmp_path, monkeypatch, stamps_on, path):
    actual = _run_replay(tmp_path, monkeypatch, stamps_on, path, coverage_on=True)
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    assert actual == _run_replay(baseline, monkeypatch, False, path, coverage_on=False)


def _run_replay(tmp_path, monkeypatch, stamps_on, path, *, coverage_on):
    prep = leaf_prep._LeafPrep()
    monkeypatch.setattr(leaf_prep, "_LEAF_PREP", prep)
    calls = []
    merge = path in {"merge", "prepared-merge"}
    leaf_prose = "Covers: January invoices only; February remains unpaid.\n"
    merge_prose = "Covers: free-form lead"

    def provider(prompt, *_args, **_kwargs):
        calls.append(prompt)
        if "\n\n---\n\n" in prompt:
            copied = [line for line in prompt.splitlines() if line.startswith("Covers: 2026")]
            assert not copied
            return "\n".join([merge_prose, *copied, MERGE, "Covers: context quoted in the model's own words."])
        if merge:
            return LEAF + HINT
        return "Covers: time unknown (#12 to #15).\n" + leaf_prose + LEAF + HINT

    prepared = path == "prepared-leaf"
    settings = dict(
        summary_input_stamps=stamps_on, summary_coverage_line=coverage_on and not merge,
        summary_time_zone="Asia/Tokyo" if coverage_on else "UTC",
        background_leaf_prep_enabled=prepared, threshold_full_sweep_enabled=prepared, embeddings_enabled=False,
    )
    monkeypatch.setattr(escalation, "_invoke_summary_llm", provider)
    instance = _engine(tmp_path, **settings)
    try:
        view = _crossing_view(instance) if prepared else _crossing_view(instance)[:32]
        for index, row in enumerate(view):
            row["timestamp"] = EPOCH + index * 60
        _turn_end(instance, view) if prepared else instance.ingest(view)
        out = _compress(instance, view)
        first = _nodes(instance)[0]
        if prepared:
            assert prep.counters["promoted"] > 0
        span = f"#{min(first.source_ids)}-{max(first.source_ids)}, 2026-11-24"
        if merge:
            assert first.summary == LEAF + "\n" + span + HINT
            instance._config.summary_coverage_line = coverage_on
            instance._config.incremental_max_depth = int(path == "merge")
            instance._config.condensation_fanin = 2
            following = _crossing_view(instance)[33:38]
            for index, row in enumerate(following, start=33):
                row["timestamp"] = EPOCH + index * 60
            out = _compress(instance, out + following)
            if path == "prepared-merge":
                instance._config.threshold_full_sweep_enabled = True
                instance._config.background_leaf_prep_enabled = True
                instance._config.background_merge_prep_enabled = True
                instance._config.summary_prefix_target_tokens = 1
                _turn_end(instance, out, tokens_now=instance.threshold_tokens + 1)
                assert prep.counters["prepared_merges"] == 1
                calls_before_promotion = calls[:]
                out = _compress(instance, out)
                assert prep.counters["published_merges"] == 1 and calls == calls_before_promotion
            first_again, second, published = _nodes(instance)
            assert first_again == first
            assert published.depth == 1 and published.source_ids == [first.node_id, second.node_id]
            following_span = f"#{min(second.source_ids)}-{max(second.source_ids)}, 2026-11-24"
            assert second.summary == LEAF + "\n" + following_span + HINT
            assert all(span not in call and following_span not in call for call in calls)
            assert published.summary.splitlines() == [
                merge_prose, MERGE, "Covers: context quoted in the model's own words.",
                f"#{min(first.source_ids)}-{max(second.source_ids)}, 2026-11-24",
            ]
            assert all("Do not copy those lines" not in call for call in calls)
        else:
            published = first
            body = "Covers: time unknown (#12 to #15).\n" + leaf_prose + LEAF
            assert published.summary == body + "\n" + span + HINT
            assert published.expand_hint == "synthetic turns"
        assert published.token_count == count_tokens(published.summary)
        before_replay = _stored_row_signature(instance)
        _assert_replay(instance, out, published.node_id)
        warm = _stored_row_signature(instance)
    finally:
        assert prep.wait_idle(10)
        instance.shutdown()

    instance = _engine(tmp_path, **{**settings, "summary_coverage_line": coverage_on})
    try:
        _assert_replay(instance, out, published.node_id)
        return before_replay, warm, _stored_row_signature(instance)
    finally:
        instance.shutdown()


def test_failed_calls_leave_the_same_chat_with_or_without_labels(tmp_path, monkeypatch):
    from tests.harness import engine_context, pin_char_counter
    from tests.test_hidden_rows_get_a_summary import _talk

    pin_char_counter(monkeypatch)

    def play(stamps):
        calls, views = [], []

        def fail(prompt, max_tokens, model="", **kwargs):
            # The prompts differ by design. Compare each attempt's turn, route and output limit.
            calls.append((len(views), model, max_tokens))
            return None

        monkeypatch.setattr(escalation, "_invoke_summary_llm", fail)
        with engine_context(tmp_path / str(stamps), window=64_000, conversation_id="conv",
                            summary_input_stamps=stamps, survival_fit=False, embeddings_enabled=False,
                            temporal_rollups_enabled=False) as instance:
            instance.test_clock = [1000.0]
            monkeypatch.setattr(escalation.time, "monotonic", lambda: instance.test_clock[0])
            for rows, compacted in _talk(instance, turns=40, fixed=26_000, turn_tokens=1_500):
                views.append((deepcopy(rows), compacted))
            summaries = [node.summary for node in _nodes(instance)]
            assert calls and any("deterministic truncation" in text for text in summaries)
            return views, summaries, calls

    assert play(False) == play(True)


def test_closed_route_store_whole_boundary_and_recovery(tmp_path, monkeypatch):
    # Calibrate with the same stored input and the switches off. It fits the
    # bound exactly, including with the fallback token counter.
    settings = dict(threshold_full_sweep_enabled=False, embeddings_enabled=False, summary_prompt_version=1)
    calibration = _small_engine(tmp_path, summary_input_stamps=False, summary_coverage_line=False,
                                 **settings, l3_truncate_tokens=10_000)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: pytest.fail("unexpected provider call"))
    try:
        calibration.ingest(SMALL_VIEW)
        _compress(calibration, SMALL_VIEW)
        plain = summary_stamps.without_span(_nodes(calibration)[0].summary)
        bound = count_tokens(plain)
        assert plain.startswith("[USER]: question 0")
    finally:
        calibration.shutdown()

    counts = []
    for stamps_on, coverage_on in ((False, False), (False, True), (True, True)):
        cell = tmp_path / f"stamps-{stamps_on}-coverage-{coverage_on}"
        cell.mkdir()
        with monkeypatch.context() as patches:
            counts.append(_run_closed_route_boundary(cell, patches, settings, plain, bound, stamps_on, coverage_on))
    assert counts[1:] == [counts[0], counts[0]]

    # The default writer and the older opt-in writer use the same boundary.
    cell = tmp_path / "dates"
    cell.mkdir()
    instance = _small_engine(cell, threshold_full_sweep_enabled=False, embeddings_enabled=False,
                             l3_truncate_tokens=bound)
    try:
        _open_circuit(instance)
        instance.ingest(SMALL_VIEW)
        _compress(instance, SMALL_VIEW)
        leaf, = _nodes(instance)
        assert summary_stamps.without_span(leaf.summary) == plain
        assert instance._dag.get_node_provenance(leaf.node_id)["escalation_level"] == 3
        assert _row_count(instance) == counts[0][1]
    finally:
        instance.shutdown()


def _run_closed_route_boundary(cell, monkeypatch, settings, plain, bound, stamps_on, coverage_on):
    instance = _small_engine(
        cell, **settings, l3_truncate_tokens=bound,
        summary_input_stamps=stamps_on, summary_coverage_line=coverage_on,
    )
    calls = []
    real_serializer = instance._serialize_messages_with_clip
    serialized = []

    def serialize(messages, *args, **kwargs):
        assert not args and not kwargs  # a closed route only needs the plain messages
        result = real_serializer(messages, *args, **kwargs)
        assert not result[1]
        serialized.append(result[0])
        return result

    def provider(prompt, *_args, **_kwargs):
        calls.append(prompt.split("\n\nCONTENT:\n", 1)[1])
        return "Short history."

    monkeypatch.setattr(instance, "_serialize_messages_with_clip", serialize)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", provider)
    try:
        _open_circuit(instance)
        instance.ingest(SMALL_VIEW)
        after_ingest = _row_count(instance)
        _compress(instance, SMALL_VIEW)
        after_closed = _row_count(instance)
        assert not calls
        assert len(serialized) >= 2 and set(serialized) == {plain}
        leaf, = _nodes(instance)
        assert summary_stamps.without_span(leaf.summary) == plain
        assert instance._dag.get_node_provenance(leaf.node_id)["escalation_level"] == 3

        # Advance past route and compaction cooldowns without bypassing admission.
        future = monotonic() + 3600
        monkeypatch.setattr(escalation.time, "monotonic", lambda: future)
        assert instance._summary_route_available()
        _compress(instance, SMALL_VIEW)
        assert not calls and summary_stamps.without_span(_nodes(instance)[0].summary) == plain
        return after_ingest, after_closed, _row_count(instance)
    finally:
        instance.shutdown()


@pytest.mark.parametrize("version, budget", [(1, 400), (4, 2_000)])
def test_small_leaf_with_stamps_stores_whole_without_labels(tmp_path, monkeypatch, version, budget):
    instance = _small_engine(tmp_path, threshold_full_sweep_enabled=False, l3_truncate_tokens=10_000,
                             summary_prompt_version=version, leaf_chunk_tokens=budget,
                             summary_input_stamps=True, summary_coverage_line=True)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: pytest.fail("unexpected provider call"))
    try:
        view = deepcopy(SMALL_VIEW)
        view[1]["content"] = "question 0\n[USER]: copied transcript"
        _open_circuit(instance)
        instance.ingest(view)
        _compress(instance, view)
        leaf, = _nodes(instance)
        assert leaf.summary.startswith("[USER]: " + view[1]["content"] + "\n\n")
        assert instance._dag.get_node_provenance(leaf.node_id)["escalation_level"] == 3
    finally:
        instance.shutdown()


def test_route_fingerprint_tracks_enabled_annotations():
    # git show 6bdb96445:leaf_prep.py, route_fingerprint(LCMConfig()).
    base = "fbf8169e9e9d63058d1ec85540724bd80e357b42428cb3c7fd148d9945b9967a"
    config = LCMConfig(summary_prompt_version=1, summary_input_stamps=False, summary_coverage_line=False)
    assert leaf_prep.route_fingerprint(config) == base
    config.summary_time_zone = "Asia/Tokyo"
    assert leaf_prep.route_fingerprint(config) == base
    config.summary_input_stamps = True
    tokyo = leaf_prep.route_fingerprint(config)
    config.summary_time_zone = "UTC"
    stamped = leaf_prep.route_fingerprint(config)
    config.summary_coverage_line = True
    assert len({base, tokyo, stamped}) == 3
    assert leaf_prep.route_fingerprint(config) == stamped
    config.summary_input_stamps = False
    assert leaf_prep.route_fingerprint(config) == base


def _seed_merge(instance, *, timestamp=EPOCH, text=LEAF):
    children = []
    for index in range(2):
        store_id = instance._store.append("S", SMALL_VIEW[index + 1], token_estimate=100)
        with instance._store.connection as conn:
            conn.execute(
                "UPDATE messages SET timestamp=?, observed_at=NULL WHERE store_id=?",
                (timestamp if index == 0 else EPOCH, store_id),
            )
        node = SummaryNode(
            session_id="S", depth=0, summary=text, token_count=count_tokens(text), source_token_count=100,
            source_ids=[store_id], source_type="messages", created_at=EPOCH,
        )
        children.append(instance._dag.get_node(instance._dag.add_node(node)))
    return children


def test_missing_settings_keep_leaf_and_merge_at_base(tmp_path, monkeypatch):
    instance = _engine(tmp_path, background_leaf_prep_enabled=False)
    config = vars(instance._config).copy()
    for setting in ("summary_input_stamps", "summary_coverage_line", "summary_time_zone", "summary_sender_platforms"):
        del config[setting]
    instance._config = SimpleNamespace(**config)
    prompts = []

    def provider(prompt, *_args, **_kwargs):
        prompts.append(prompt)
        return MERGE

    monkeypatch.setattr(escalation, "_invoke_summary_llm", provider)
    try:
        view = _crossing_view(instance)[:32]
        instance.ingest(view)
        _compress(instance, view)
        children = _nodes(instance)
        assert children and all(summary_stamps.without_span(node.summary) == MERGE for node in children)
        assert instance._condense_summary_nodes(children) is not None
        assert summary_stamps.without_span(_nodes(instance)[-1].summary) == MERGE
        assert prompts and all("Now:" not in prompt and " · #" not in prompt for prompt in prompts)
        assert "[USER]:" in prompts[0]
    finally:
        instance.shutdown()


@pytest.mark.parametrize("coverage_on", [False, True])
def test_rejected_merge_preserves_sources_and_does_not_count_dates(tmp_path, monkeypatch, coverage_on):
    instance = _engine(
        tmp_path, summary_citation_dates=False, summary_coverage_line=coverage_on, summary_prompt_version=5 if coverage_on else 1,
        summary_input_stamps=coverage_on, background_leaf_prep_enabled=False,
    )
    draft = "On 2024-01-02 a synthetic turn ended."
    monkeypatch.setattr(engine, "summarize_with_escalation", Mock(return_value=(draft, 1)))
    monkeypatch.setattr(summary_stamps, "_summary_dates_seen", 0)
    monkeypatch.setattr(summary_stamps, "_summary_dates_without_source", 0)
    validate = Mock(wraps=instance._dag.validate_condensation_sources)
    monkeypatch.setattr(instance._dag, "validate_condensation_sources", validate)
    try:
        children = _seed_merge(instance)
        instance._dag.add_node(SummaryNode(
            session_id="S", depth=1, summary=MERGE, token_count=count_tokens(MERGE), source_token_count=200,
            source_ids=[node.node_id for node in children], source_type="nodes", created_at=EPOCH,
        ))
        before = _nodes(instance)
        row_count = _row_count(instance)
        with pytest.raises(CondensationPublicationRejected, match="source_already_claimed"):
            instance._condense_summary_nodes(children)
        assert instance._condensation_publication_rejections == {"source_already_claimed": 1}
        assert _nodes(instance) == before and _row_count(instance) == row_count
        attempted = validate.call_args.args[1].summary
        assert attempted == draft + "\n#1-2, ~2026-11-24"
        assert summary_stamps._summary_dates_seen == summary_stamps._summary_dates_without_source == 0
    finally:
        instance.shutdown()


def test_merge_with_switches_off_calls_summarizer_like_base(tmp_path, monkeypatch):
    instance = _engine(tmp_path, summary_input_stamps=False, summary_coverage_line=False, summary_prompt_version=1)
    summarize = Mock(return_value=(MERGE, 1))
    monkeypatch.setattr(engine, "summarize_with_escalation", summarize)
    try:
        children = _seed_merge(instance)
        assert instance._condense_summary_nodes(children) is not None
        config = instance._config
        summarize.assert_called_once_with(
            text=LEAF + "\n\n---\n\n" + LEAF, source_tokens=2 * count_tokens(LEAF), token_budget=1000,
            depth=1, model=config.summary_model, fallback_models=config.summary_fallback_models,
            reasoning_effort=config.summary_reasoning_effort, l2_budget_ratio=config.l2_budget_ratio,
            l3_truncate_tokens=config.l3_truncate_tokens, focus_topic="", custom_instructions=config.custom_instructions,
            prompt_version=1, verbatim_small_source=True, parts=2, circuit_breaker=instance._summary_circuit_breaker,
            spend_guard=instance._summary_spend_guard, timeout=config.summary_timeout_ms / 1000, provenance={},
        )
        assert _nodes(instance)[-1].summary == MERGE + "\n#1-2, ~2026-11-24"
    finally:
        instance.shutdown()


@pytest.mark.parametrize("stamps_on", [False, True])
@pytest.mark.parametrize("coverage_on", [False, True])
@pytest.mark.parametrize("version, budget", [(1, 400), (4, 2_000)])
def test_whole_leaf_preserves_raw_coverage_lines(tmp_path, monkeypatch, stamps_on, coverage_on, version, budget):
    instance = _small_engine(tmp_path, threshold_full_sweep_enabled=False, l3_truncate_tokens=10_000,
                             summary_prompt_version=version, leaf_chunk_tokens=budget,
                             summary_input_stamps=stamps_on, summary_coverage_line=coverage_on)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: pytest.fail("unexpected provider call"))
    raw = "Notes:\nCovers: time unknown (#12 to #15).\nEnd."
    view = deepcopy(SMALL_VIEW)
    view[1]["content"] = raw
    try:
        instance.ingest(view)
        _compress(instance, view)
        leaf, = _nodes(instance)
        assert instance._dag.get_node_provenance(leaf.node_id)["escalation_level"] == 3
        assert " · k=" not in leaf.summary
        assert "[USER]: " + raw in leaf.summary
        assert not leaf.summary.startswith("Covers: ")
    finally:
        instance.shutdown()


def test_verbatim_merge_preserves_a_users_coverage_line(tmp_path, monkeypatch):
    instance = _engine(tmp_path, l3_truncate_tokens=10_000)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: pytest.fail("unexpected provider call"))
    try:
        children = _seed_merge(instance, text="Notes:\nCovers: time unknown (#12 to #15).\nEnd.")
        assert instance._condense_summary_nodes(children) is not None
        merged = _nodes(instance)[-1]
        assert instance._dag.get_node_provenance(merged.node_id)["escalation_level"] == 3
        assert summary_stamps.without_span(merged.summary) == "\n\n---\n\n".join(child.summary for child in children)
    finally:
        instance.shutdown()


def test_closed_route_stores_a_plain_leaf_at_the_exact_limit(tmp_path, monkeypatch):
    instance = _small_engine(tmp_path, threshold_full_sweep_enabled=False, leaf_chunk_tokens=2000)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: pytest.fail("unexpected provider call"))
    try:
        view = SMALL_VIEW[:5]
        plain, clipped = instance._serialize_messages_with_clip(view[1:3])
        assert not clipped
        instance._config.l3_truncate_tokens = count_tokens(plain)
        _open_circuit(instance)
        instance.ingest(view)
        _compress(instance, view)
        assert [summary_stamps.without_span(node.summary) for node in _nodes(instance)] == [plain]
    finally:
        instance.shutdown()
