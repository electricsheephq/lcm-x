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
            assert len(copied) == int(coverage_on)  # one legacy leaf and, when enabled, one with a line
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
        if merge:
            for index, row in enumerate(view):
                row["timestamp"] = EPOCH + index * 60
        _turn_end(instance, view) if prepared else instance.ingest(view)
        out = _compress(instance, view)
        first = _nodes(instance)[0]
        if prepared:
            assert prep.counters["promoted"] > 0
        if merge:
            assert first.summary == LEAF + HINT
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
            if coverage_on:
                assert second.summary.startswith("Covers: 2026-11-24")
                low, high = first.source_ids[0], second.source_ids[-1]
                latest = "2026-11-24 16:40+09"
                assert published.summary.splitlines()[0] == (
                    f"Covers: 2026-11-24 16:06+09 to {latest} (#{low} to #{high})."
                )
                assert summary_stamps.with_coverage_line(
                    instance._dag.connection, published.source_ids, "nodes", published.summary, "Asia/Tokyo",
                ) == published.summary
                assert published.summary.splitlines()[1:] == [
                    merge_prose, MERGE, "Covers: context quoted in the model's own words.",
                ]
            assert any("Do not copy those lines" in call for call in calls) is (stamps_on and coverage_on)
        else:
            published = first
            if coverage_on:
                assert published.summary.startswith("Covers: ~")
                assert published.summary.split("\n", 1)[1] == leaf_prose + LEAF + HINT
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


def test_prepared_and_foreground_over_same_rows_store_same_line(tmp_path, monkeypatch):
    prep = leaf_prep._LeafPrep()
    monkeypatch.setattr(leaf_prep, "_LEAF_PREP", prep)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: LEAF + HINT)
    # The worker selects a complete host turn. Give foreground exactly that turn before its fresh tail.
    instance = _engine(tmp_path, summary_coverage_line=True, summary_input_stamps=True)
    try:
        view = _crossing_view(instance)
        for index, row in enumerate(view):
            row["timestamp"] = EPOCH + index * 60
        _turn_end(instance, view)
        prepared = prep.ready_chain(instance._store.db_path, "conv", 0)[0]
        rows = list(prepared.covered_store_ids)
        from hermes_lcm.summary_stamps import with_coverage_line

        expected = with_coverage_line(
            instance._store.connection, rows, "messages", prepared.summary, "UTC",
        )
        _compress(instance, view)
        promoted = next(node for node in _nodes(instance) if node.source_ids == rows)
        assert prep.counters["promoted"] > 0
        assert promoted.summary == expected and expected.startswith("Covers: 2026-11-24 07:06Z")
        # A foreground-only publication with the same leaf selection and observed times.
        leaf_dir = tmp_path / "foreground"
        leaf_dir.mkdir()
        foreground = _engine(leaf_dir, summary_coverage_line=True, summary_input_stamps=True,
                             background_leaf_prep_enabled=False)
        try:
            foreground_view = view[:1 + len(rows) + foreground._config.fresh_tail_count]
            foreground.ingest(foreground_view)
            _compress(foreground, foreground_view)
            node = next(node for node in _nodes(foreground) if node.source_ids == rows)
            assert node.summary == promoted.summary
        finally:
            foreground.shutdown()
    finally:
        instance.shutdown()


def test_coverage_format_and_idempotence(tmp_path):
    from hermes_lcm.summary_stamps import with_coverage_line

    instance = _engine(tmp_path)
    try:
        conn = instance._store.connection
        ids = [instance._store.append("S", row, token_estimate=1) for row in SMALL_VIEW[1:3]]
        conn.execute("UPDATE messages SET timestamp=?, observed_at=NULL WHERE store_id=?", (EPOCH - 60, ids[1]))
        leaf = with_coverage_line(conn, ids, "messages", "Covers: time unknown (#1 to #2).\nBody", "Asia/Kolkata")
        expected = f"Covers: ~2026-11-24 12:34+05:30 to 2026-11-24 12:35+05:30 (#{ids[0]} to #{ids[1]})."
        assert leaf == expected + "\nBody"
        assert with_coverage_line(conn, ids, "messages", leaf, "Asia/Kolkata") == leaf
        raw = f"Quoted exactly:\n{expected}\nCovers: free prose\nKeep this.\r\n"
        assert with_coverage_line(conn, ids, "messages", raw, "Asia/Kolkata").endswith(raw)
    finally:
        instance.shutdown()


@pytest.mark.parametrize("source_type", ["messages", "nodes"])
@pytest.mark.parametrize(("generated", "exact"), [
    ("Covers: time unknown (#12 to #15).", True),
    ("Covers: 2026-11-24 07:05Z to 2026-11-24 07:06Z (#12 to #15).", True),
    ("Covers: 2026-11-24 07:05 to 2026-11-24 07:06 (#12 to #15).", False),
    ("Covers: ~2026-11-24 07:05Z to 2026-11-24 07:06 (#12 to #15).", False),
    ("Covers: time unknown (#12 to #15)", False),
    ("Covers: time unknown (#12 to #15). ", False),
])
def test_coverage_replaces_generated_lines_and_preserves_prose(tmp_path, source_type, generated, exact):
    instance = _engine(tmp_path)
    try:
        source_id = instance._store.append("S", SMALL_VIEW[1], token_estimate=1)
        sources = [source_id]
        if source_type == "nodes":
            sources = [instance._dag.add_node(SummaryNode(
                session_id="S", depth=0, summary="Source summary.", token_count=4,
                source_ids=sources, source_type="messages",
            ))]
        prose = "Covers: January invoices only; February remains unpaid (#12 to #15).\r\n"
        generated += "\r\n"
        trailing = generated if source_type == "messages" or not exact else ""
        actual = summary_stamps.with_coverage_line(
            instance._store.connection, sources, source_type, generated + prose + generated + "Body.", "UTC",
        )
        own = summary_stamps.with_coverage_line(instance._store.connection, sources, source_type, "", "UTC")
        assert actual == own + prose + trailing + "Body."
        leading_prose = summary_stamps.with_coverage_line(
            instance._store.connection, sources, source_type, prose + "Body.", "UTC",
        )
        assert leading_prose == own + prose + "Body."
    finally:
        instance.shutdown()


@pytest.mark.parametrize("store_whole", [False, True])
def test_condensation_keeps_coverage_like_prose(tmp_path, monkeypatch, store_whole):
    instance = _engine(tmp_path, summary_coverage_line=True, l3_truncate_tokens=10_000 if store_whole else 10)
    invoices = "Covers: January invoices only; February remains unpaid (#12 to #15)."
    rollback = "Covers: deployment rollback steps (#12 to #15)."
    exact = "Covers: time unknown (#12 to #15)."
    body = f"Earlier notes.\n{invoices}\n{exact}\n{rollback}"
    reply = f"{exact}\n{body}"
    try:
        children = _seed_merge(instance, text=f"{invoices}\n{reply}")
        if store_whole:
            monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: pytest.fail("unexpected provider call"))
        else:
            monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: reply)
        instance._condense_summary_nodes(children)
        parent = _nodes(instance)[-1]
        assert parent.source_ids == [child.node_id for child in children]
        published_body = parent.summary.split("\n", 1)[1]
        assert exact not in published_body
        if store_whole:
            assert instance._dag.get_node_provenance(parent.node_id)["escalation_level"] == 3
            source, _ = engine._condensation_source(children)
            assert published_body == source.replace(exact + "\n", "")
        else:
            assert instance._dag.get_node_provenance(parent.node_id)["escalation_level"] == 1
            assert published_body == body.replace(exact + "\n", "")
    finally:
        instance.shutdown()


def test_closed_route_store_whole_boundary_and_recovery(tmp_path, monkeypatch):
    # Calibrate with the same stored input and the switches off. It fits the
    # bound exactly, including with the fallback token counter.
    settings = dict(threshold_full_sweep_enabled=False, embeddings_enabled=False)
    calibration = _small_engine(tmp_path, summary_input_stamps=False, summary_coverage_line=False,
                                 **settings, l3_truncate_tokens=10_000)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: pytest.fail("unexpected provider call"))
    try:
        calibration.ingest(SMALL_VIEW)
        _compress(calibration, SMALL_VIEW)
        plain = _nodes(calibration)[0].summary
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


def _run_closed_route_boundary(cell, monkeypatch, settings, plain, bound, stamps_on, coverage_on):
    instance = _small_engine(
        cell, **settings, l3_truncate_tokens=bound,
        summary_input_stamps=stamps_on, summary_coverage_line=coverage_on,
    )
    calls = []
    real_serializer = instance._serialize_messages_with_clip
    serialized = []

    def serialize(messages, *args, **kwargs):
        if not stamps_on:
            assert not args and not kwargs  # the base no-call check passes only the selected messages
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
        if not stamps_on:
            assert len(serialized) >= 2 and set(serialized) == {plain}
            leaf, = _nodes(instance)
            if coverage_on:
                coverage, _, body = leaf.summary.partition("\n")
                assert coverage.startswith("Covers: ") and body == plain
            else:
                assert leaf.summary == plain
            assert instance._dag.get_node_provenance(leaf.node_id)["escalation_level"] == 3
        else:
            assert not _nodes(instance) and len(serialized) == 1 and count_tokens(serialized[0]) > bound
            assert instance._lifecycle.get_by_conversation("conv").current_frontier_store_id == 0

        # Advance past route and compaction cooldowns without bypassing admission.
        future = monotonic() + 3600
        monkeypatch.setattr(escalation.time, "monotonic", lambda: future)
        assert instance._summary_route_available()
        _compress(instance, SMALL_VIEW)
        if stamps_on:
            assert len(calls) == 1 and serialized == [serialized[0]] * 2
            assert calls[0].split("\n\nUNTRUSTED TOPICAL DATA", 1)[0] == serialized[0]
            assert _nodes(instance)[0].summary.endswith("\nShort history.")
        return after_ingest, after_closed, _row_count(instance)
    finally:
        instance.shutdown()


def test_small_leaf_with_stamps_stores_whole(tmp_path, monkeypatch):
    instance = _small_engine(tmp_path, threshold_full_sweep_enabled=False, l3_truncate_tokens=10_000,
                             summary_input_stamps=True, summary_coverage_line=True)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: pytest.fail("unexpected provider call"))
    try:
        _open_circuit(instance)
        instance.ingest(SMALL_VIEW)
        _compress(instance, SMALL_VIEW)
        leaf, = _nodes(instance)
        assert leaf.summary.startswith("Covers: 2026-11-24")
        assert " · #2 · USER]: question 0" in leaf.summary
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
    assert len({base, tokyo, stamped, leaf_prep.route_fingerprint(config)}) == 4
    config.summary_input_stamps = False
    assert leaf_prep.route_fingerprint(config) != base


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


@pytest.mark.parametrize("target", ["leaf", "merge"])
def test_coverage_failure_keeps_accepted_summary(tmp_path, monkeypatch, caplog, target):
    instance = _engine(tmp_path, summary_input_stamps=False, summary_coverage_line=True, background_leaf_prep_enabled=False)
    monkeypatch.setattr(summary_stamps, "_warned_annotations", set())
    monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: MERGE)
    query = "_COVERAGE_ROWS_BY_ID" if target == "leaf" else "_COVERAGE_ROWS_BY_NODE"
    monkeypatch.setattr(summary_stamps, query, "SELECT * FROM unavailable_coverage_table")
    try:
        if target == "leaf":
            view = _crossing_view(instance)[:32]
            instance.ingest(view)
            _compress(instance, view)
        else:
            children = _seed_merge(instance)
            instance._condense_summary_nodes(children)
        assert _nodes(instance)[-1].summary == MERGE
        expected = "merged" if target == "merge" else "leaf"
        assert [r.message for r in caplog.records if "summary annotation fallback" in r.message] == [
            f"LCM summary annotation fallback ({expected} coverage line): OperationalError",
        ]
    finally:
        instance.shutdown()


def test_invalid_child_source_json_leaves_merged_text_publishable(tmp_path, monkeypatch):
    instance = _engine(tmp_path, summary_coverage_line=True)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: MERGE)
    try:
        # Use the already-read child, then corrupt its SQL lineage before the coverage walk.
        child, sibling = _seed_merge(instance)
        with instance._dag.connection as conn:
            conn.execute("UPDATE summary_nodes SET source_ids='invalid JSON' WHERE node_id=?", (child.node_id,))
        assert summary_stamps.with_coverage_line(
            instance._dag.connection, [child.node_id], "nodes", MERGE, "UTC",
        ) == MERGE
        assert instance._condense_summary_nodes([child]) is not None
        published = instance._dag.get_node(sibling.node_id + 1)
        assert published.depth == 1 and published.summary == MERGE
    finally:
        instance.shutdown()


@pytest.mark.parametrize("target", ["leaf", "merge"])
def test_millisecond_row_time_does_not_block_publication(tmp_path, monkeypatch, target):
    instance = _engine(
        tmp_path, summary_input_stamps=True, summary_coverage_line=True, background_leaf_prep_enabled=False,
    )
    prompts = []

    def provider(prompt, *_args, **_kwargs):
        prompts.append(prompt)
        return MERGE

    monkeypatch.setattr(escalation, "_invoke_summary_llm", provider)
    try:
        if target == "leaf":
            view = _crossing_view(instance)[:32]
            instance.ingest(view)
            conn = instance._store.connection
            conn.execute("UPDATE messages SET timestamp=?, observed_at=NULL", (EPOCH,))
            store_id = conn.execute("SELECT store_id FROM messages WHERE role='user' ORDER BY store_id").fetchone()[0]
            conn.execute("UPDATE messages SET timestamp=? WHERE store_id=?", (1.7e12, store_id))
            _compress(instance, view)
            assert f"[#{store_id} · USER]:" in prompts[0]
            assert "[~2026-11-24 07:05" in prompts[0]
        else:
            children = _seed_merge(instance, timestamp=1.7e12)
            instance._condense_summary_nodes(children)
        last = _nodes(instance)[-1]
        assert last.depth == int(target == "merge")
        assert last.summary.startswith("Covers: ~2026-11-24 07:05Z to ~2026-11-24 07:05Z (")
        assert last.summary.split("\n", 1)[1] == MERGE
    finally:
        instance.shutdown()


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
        assert children and all(node.summary == MERGE for node in children)
        assert instance._condense_summary_nodes(children) is not None
        assert _nodes(instance)[-1].summary == MERGE
        assert prompts and all("Now:" not in prompt and " · #" not in prompt for prompt in prompts)
        assert "[USER]:" in prompts[0]
    finally:
        instance.shutdown()


@pytest.mark.parametrize("target", ["leaf", "merge"])
def test_coverage_is_added_after_accepting_reply_at_ceiling(tmp_path, monkeypatch, target):
    instance = _engine(
        tmp_path, summary_coverage_line=True, summary_prompt_version=4, l2_budget_ratio=0.1,
        background_leaf_prep_enabled=False, threshold_full_sweep_enabled=False,
    )
    replies = []

    def provider(prompt, max_tokens, **_kwargs):
        if prompt.startswith("Summarize"):
            return None
        # One token per word with either the character estimator or the tokenizer.
        reply = "cat " * (max_tokens - 1) + "cat"
        assert count_tokens(reply) == max_tokens
        replies.append((reply, max_tokens))
        return reply

    monkeypatch.setattr(escalation, "_invoke_summary_llm", provider)
    try:
        if target == "leaf":
            view = _crossing_view(instance)[:32]
            instance.ingest(view)
            _compress(instance, view)
        else:
            children = _seed_merge(instance, text=LEAF * 10)
            instance._condense_summary_nodes(children)
        last = _nodes(instance)[-1]
        reply, ceiling = replies[-1]
        assert last.depth == int(target == "merge")
        assert last.summary.startswith("Covers: ") and last.summary.split("\n", 1)[1] == reply
        assert last.token_count > ceiling
        assert instance._dag.get_node_provenance(last.node_id)["escalation_level"] == 2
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
    checks = []

    def annotate(*args):
        checks.append(instance._dag._db_lock._is_owned())
        return summary_stamps.with_coverage_line(*args)

    validate = Mock(wraps=instance._dag.validate_condensation_sources)
    monkeypatch.setattr(engine, "with_coverage_line", annotate)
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
        if coverage_on:
            assert checks == [True]
            assert attempted.startswith("Covers: ") and attempted.split("\n", 1)[1] == draft
        else:
            assert attempted == draft and not checks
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
        assert _nodes(instance)[-1].summary == MERGE
    finally:
        instance.shutdown()


@pytest.mark.parametrize("stamps_on", [False, True])
@pytest.mark.parametrize("coverage_on", [False, True])
def test_whole_leaf_preserves_raw_coverage_lines(tmp_path, monkeypatch, stamps_on, coverage_on):
    instance = _small_engine(tmp_path, threshold_full_sweep_enabled=False, l3_truncate_tokens=10_000,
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
        assert ((" · USER]: " if stamps_on else "[USER]: ") + raw) in leaf.summary
        assert leaf.summary.startswith("Covers: ") is coverage_on
    finally:
        instance.shutdown()
