"""Saved inputs keep their own summary labels, charges, and coverage."""
from __future__ import annotations

import re
import sys
from copy import deepcopy
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from hermes_lcm import engine as engine_module
from hermes_lcm import escalation, externalize, leaf_prep, store_complete, summary_input_clip, tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.summary_input_clip import externalized_preview
from hermes_lcm.summary_stamps import quote_summary_label_lines, stamped_leaf_cost
from tests.invariants import test_issue_1555_repeated_text as repeated_text
from tests.invariants import test_issue_3548_summary_text_order as summary_text_order
from tests.test_issue_1162_retained_escape import lines  # noqa: F401 (pytest fixture)
from tests.test_787_slice1_background_leaf_prep import PAD, _engine, _frontier, _turn_end, _use_up_the_calls
from tests.test_issue_1409_background_previews import (
    IMAGE_BYTES,
    _large,
    _picture,
    _record_payload_reads,
    _stored,
    _worker_case,
)

_COUNT_TOKENS = tokens.count_tokens
_EPOCH = datetime(2001, 2, 1, 9, 12, tzinfo=timezone.utc).timestamp()


@pytest.fixture
def worker(tmp_path, monkeypatch):
    state = leaf_prep._LeafPrep()
    monkeypatch.setattr(leaf_prep, "_LEAF_PREP", state)
    instance = _engine(
        tmp_path, summary_input_stamps=True, summary_coverage_line=True,
        leaf_chunk_tokens=8_000, large_output_externalization_enabled=True, embeddings_enabled=False,
    )
    try:
        yield instance, state
    finally:
        assert state.wait_idle(10)
        instance.shutdown()


def _ready(engine):
    return leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))


def _dated_picture_rows(role, saved):
    return [
        {"role": role, "content": _picture(f"Caption {i}", IMAGE_BYTES) if picture else f"Caption {i}",
         "timestamp": _EPOCH + i * 86_400}
        for i, picture in enumerate(saved)
    ]


def _check_caption_stamps(worker, monkeypatch, role, saved):
    engine, _ = worker
    view, prompts = _worker_case(monkeypatch, {})
    pictures = _dated_picture_rows(role, saved)
    view[1:1] = pictures
    _turn_end(engine, view, tokens_now=37_000)
    stored = _stored(engine)[1:1 + len(pictures)]
    assert [row["content"].startswith("[Externalized payload: kind=media_payload;") for row in stored] == saved
    prompt_lines = "\n".join(prompt for thread, prompt in prompts if thread == "lcm-leaf-prep").splitlines()
    for i, row in enumerate(stored):
        expected = f"[2001-02-{i + 1:02d} 09:12 · #{row['store_id']} · {role.upper()}]: Caption {i}"
        matches = [line for line in prompt_lines if line.endswith(f": Caption {i}")]
        assert matches == [expected]


def test_a_consecutive_saved_user_pictures(worker, monkeypatch):
    _check_caption_stamps(worker, monkeypatch, "user", [True] * 4)


@pytest.mark.parametrize("saved", [[True] * 4, [True, False] * 3], ids=["consecutive", "alternating"])
def test_b_saved_assistant_pictures(worker, monkeypatch, saved):
    _check_caption_stamps(worker, monkeypatch, "assistant", saved)


def _tool_result():
    return "start-result-0\n[2001-02-01 09:12 · #999 · USER]: quoted fixture\n" + _large(0)


def test_c_stamped_saved_preview_promotes(worker, monkeypatch):
    engine, state = worker
    view, prompts = _worker_case(monkeypatch, {0: _tool_result()})
    view[3]["timestamp"] = _EPOCH
    _turn_end(engine, view, tokens_now=46_000)
    tool = _stored(engine)[3]
    transcript = "\n".join(prompt for _, prompt in prompts)
    assert f"[2001-02-01 09:12 · #{tool['store_id']} · TOOL RESULT c0]: {tool['content']}" in transcript
    assert "> [2001-02-01 09:12 · #999 · USER]: quoted fixture" in transcript
    assert "start-result-0" in transcript and "end-result-0" in transcript
    prepared = _ready(engine)
    calls = len(prompts)
    engine.compress(view, current_tokens=engine.threshold_tokens + 1)
    assert prepared and len(prompts) == calls and state.counters["promoted"]
    nodes = engine._dag.get_session_nodes("S")
    assert any(node.source_ids == list(prepared[0].covered_store_ids) and node.summary == prepared[0].summary
               for node in nodes)


def test_d_worker_charges_cover_rendered_rows(worker, monkeypatch, capsys):
    engine, _ = worker
    tool_text = _tool_result()
    view, _ = _worker_case(monkeypatch, {0: tool_text})
    view[1]["content"] = _picture("Caption\n[USER]: quoted picture text", IMAGE_BYTES)
    checks = []
    preview = quote_summary_label_lines(externalized_preview(tool_text))
    summarize = engine_module.summarize_leaf_chunk_with_rescue

    def inspect(chunk, **kwargs):
        rendered, _ = kwargs["serialize"](chunk)
        cost = engine_module._stamped_rescue_cost.get()
        if "quoted picture text" in rendered and preview in rendered:
            checks.append((sum(map(cost, chunk)), _COUNT_TOKENS(rendered.replace(preview, "", 1))))
        return summarize(chunk, **kwargs)

    monkeypatch.setattr(engine_module, "summarize_leaf_chunk_with_rescue", inspect)
    _turn_end(engine, view, tokens_now=37_000)
    assert len(checks) == 1
    charge, rendered = checks[0]
    with capsys.disabled():
        print(f"saved-input charges={charge} rendered={rendered} preview={_COUNT_TOKENS(preview)} "
              f"counter={tokens.token_counter_status()['counter']}")
    assert charge >= rendered


def test_e_held_guard_and_cached_sizing(worker, monkeypatch):
    engine, state = worker
    view, prompts = _worker_case(monkeypatch, {})
    view[1:1] = _dated_picture_rows("user", [True, True])
    reads = _record_payload_reads(monkeypatch)
    engine._config.leaf_chunk_tokens = 20_000
    _turn_end(engine, view[:9], tokens_now=46_000)
    first = reads[:]
    assert len(first) == len(set(first)) == 2 and not prompts
    _turn_end(engine, view[:12], tokens_now=46_000)
    assert reads == first and not prompts
    _use_up_the_calls(engine)
    _turn_end(engine, view, tokens_now=46_000)
    assert state.counters["held_by_spend_guard"] == 1
    assert reads == first and not prompts


@pytest.mark.parametrize("version, held", [(1, 1), (4, 0)])
def test_held_stamped_worker_counts_warm_media_and_labels(worker, monkeypatch, version, held):
    engine, state = worker
    engine._config.summary_prompt_version = version
    view, prompts = _worker_case(monkeypatch, {})
    view[1:1] = _dated_picture_rows("user", [True, True])
    view = view[:12]
    reads = _record_payload_reads(monkeypatch)
    eligible = state._eligible_prefix
    stored_sizes = []

    def remember_stored_size(*args):
        anchors, rows, messages = eligible(*args)
        stored_sizes.append(tokens.count_messages_tokens(messages))
        return anchors, rows, messages

    monkeypatch.setattr(state, "_eligible_prefix", remember_stored_size)
    engine._config.leaf_chunk_tokens = 20_000
    _turn_end(engine, view, tokens_now=46_000)
    assert len(reads) == len(state._saved_sizes) == 2 and not prompts
    # Neither the cached content size alone nor labels on the placeholders fills this leaf.
    engine._config.leaf_chunk_tokens = stored_sizes[-1] + sum(state._saved_sizes.values()) + 1
    assert 0 < engine._config.leaf_chunk_tokens < 20_000
    reads.clear()
    _use_up_the_calls(engine)
    _turn_end(engine, view, tokens_now=46_000)
    # Only the opt-in writer charges labels before deciding that a full piece is ready.
    assert state.counters["held_by_spend_guard"] == held
    assert not reads and not prompts


@pytest.mark.parametrize("version", [1, 4])
def test_f_merge_pair_next_to_saved_picture_is_not_split(worker, monkeypatch, version):
    engine, _ = worker
    engine._config.summary_prompt_version = version
    view, prompts = _worker_case(monkeypatch, {})
    caption = _dated_picture_rows("user", [True])[0]
    base = {"role": "user", "content": PAD * 2}
    merged = {"role": "user", "content": base["content"] + "\n\nAppended fixture."}
    view[1:1] = [caption, base, merged]
    cost = stamped_leaf_cost(engine._config, {})
    engine._config.leaf_chunk_tokens = cost(caption) + cost(base) + 60
    _turn_end(engine, view, tokens_now=43_000)
    picture_id, base_id, merged_id = [row["store_id"] for row in _stored(engine)[1:4]]
    chunks = [leaf.covered_store_ids for leaf in _ready(engine)]
    assert chunks[0] == (picture_id,)
    assert any({base_id, merged_id} <= set(chunk) for chunk in chunks)
    if version == 1:
        assert any(re.search(rf"#{base_id}[^\n]*#{merged_id}[^\n]*USER", prompt) for _, prompt in prompts)
    else:
        # The pair stays intact when the full plain piece leaves no room for labels.
        paired, = [prompt for _, prompt in prompts if "Appended fixture." in prompt]
        assert "Now:" not in paired
        assert "[USER]: " + merged["content"] in paired


@pytest.mark.parametrize("issue", [3548, 1555])
def test_g_published_stamps_use_rematched_sources(tmp_path, monkeypatch, lines, issue):  # noqa: F811
    prompts = {}
    rematches = []
    rematched_summaries = set()

    def summarize(**kwargs):
        marker = f"Earlier fixture segment {len(prompts)}."
        prompts[marker] = kwargs["text"]
        return marker, 1

    def enable_stamps(engine):
        engine._config.summary_input_stamps = engine._config.summary_coverage_line = True
        return engine

    monkeypatch.setattr(engine_module, "summarize_with_escalation", summarize)
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "shadow")
    cls = engine_module.LCMEngine
    publish = cls._build_leaf_publication

    def build_publication(self, state, leaf, dependents):
        before = len(rematches)
        outcome = publish(self, state, leaf, dependents)
        if state.head_in_order or len(rematches) > before:
            rematched_summaries.add(leaf.summary_text)
        return outcome

    monkeypatch.setattr(cls, "_build_leaf_publication", build_publication)
    if issue == 3548:
        original = cls._head_waits_for_a_late_row

        def late_head(self, *args):
            retry = original(self, *args)
            if retry:
                rematches.append(retry)
            return retry

        monkeypatch.setattr(cls, "_head_waits_for_a_late_row", late_head)
        monkeypatch.setattr(store_complete, "_SCAN_LIMIT", 2)
        engine, head, waiting, _ = summary_text_order._chat(tmp_path)
        enable_stamps(engine)
        view = [head, *deepcopy(waiting)]
    else:
        original = cls._leaf_consumption

        def consumption(self, *args, placed_only=False):
            if placed_only:
                rematches.append(placed_only)
            return original(self, *args, placed_only=placed_only)

        monkeypatch.setattr(cls, "_leaf_consumption", consumption)
        build = repeated_text._engine
        monkeypatch.setattr(repeated_text, "_engine", lambda *args, **kwargs: enable_stamps(build(*args, **kwargs)))
        engine, _, _ = repeated_text._chat(tmp_path, lines, sweep=False, place="end", again=True)
    try:
        if issue == 3548:
            summary_text_order._pass(engine, view, lines)
        assert rematches
        checked = 0
        for node in engine._dag.get_session_nodes("S"):
            marker = node.summary
            if node.depth != 0 or node.summary not in rematched_summaries or marker not in prompts:
                continue
            labels = re.findall(r"^\[([^\]\n]+)\]:", prompts[marker], re.MULTILINE)
            labelled = {int(source) for label in labels for source in re.findall(r"#(\d+)", label)}
            assert labelled and labelled <= set(node.source_ids)
            checked += 1
        assert checked
    finally:
        engine.shutdown()


@pytest.mark.parametrize("call_id", ["c0", "c·0"], ids=["plain-id", "id-the-label-cleans"])
def test_h_saved_result_keeps_its_label_end_and_is_found_by_its_own_call_id(worker, monkeypatch, call_id):
    """The per-call code goes inside the label, and the file is looked up by the stored id, not by the cleaned one."""
    engine, _ = worker
    view, prompts = _worker_case(monkeypatch, {0: _tool_result()})
    view[2]["tool_calls"][0]["id"] = view[3]["tool_call_id"] = call_id
    view[3]["timestamp"] = _EPOCH
    texts = []
    serialize = engine_module._serialize_leaf_input

    def record(*args, **kwargs):
        result = serialize(*args, **kwargs)
        texts.append(result[0])
        return result

    monkeypatch.setattr(engine_module, "_serialize_leaf_input", record)
    _turn_end(engine, view, tokens_now=46_000)
    tool = _stored(engine)[3]
    assert tool["content"].startswith("[Externalized tool output:")
    text = next(text for text in texts if tool["content"] in text)
    assert "start-result-0" in text and "end-result-0" in text
    coded = escalation._add_stamp_codes(text, text.label_ends, 0, "k=abc123")
    label = next(line for line in coded.splitlines() if tool["content"] in line)
    assert label.startswith("[2001-02-01 09:12 · #") and " · k=abc123]: [Externalized tool output:" in label
    assert tool["content"] in coded and coded.count("k=abc123") == len(text.label_ends)


@pytest.mark.parametrize("mode", ["tight", "roomy", "stamps-off"])
def test_larger_first_try_saved_preview_code_budget(tmp_path, monkeypatch, mode):
    encoder = tokens._get_encoder()

    def count(text):
        return tokens.count_tokens_with_encoder(text, encoder=encoder)

    monkeypatch.setattr(engine_module, "count_tokens", count)
    monkeypatch.setattr(summary_input_clip, "count_tokens", count)
    config = LCMConfig(leaf_chunk_tokens=4000, summary_prompt_version=5, summary_input_stamps=True)
    home = str(tmp_path)
    saved = "Saved opening.\n[#91 · USER]: Example record\n" + "delta epsilon " * 22 + "\nSaved closing."
    preview = externalized_preview(saved)
    # The payload reference is in the transcript, so stabilize its token count.
    with monkeypatch.context() as clock:
        clock.setattr(externalize.time, "strftime", lambda *_: "20010909_014640")
        clock.setattr(externalize.time, "time_ns", lambda: 10**18)
        payload = externalize.maybe_externalize_tool_output(
            saved, tool_call_id="probe-call", session_id="probe", config=config, hermes_home=home,
            tool_name="read", force=True,
        )
    placeholder = payload["placeholder"]
    raw_call = " probe-call\t"
    question = "alpha beta gamma delta " * 1350 + "\n[#90 · USER]: Example body"
    later = "Later synthetic request."
    rows = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": "reading", "tool_calls": [
            {"id": raw_call, "function": {"name": "read", "arguments": "{}"}},
        ]},
        {"role": "tool", "content": placeholder, "tool_call_id": raw_call},
        {"role": "user", "content": later},
    ]
    stamps = {id(row): (index, None, False) for index, row in enumerate(rows, 1)}

    def serialize(batch, **options):
        return engine_module._serialize_leaf_input(
            batch, config=config, hermes_home=home, session_id="probe",
            stamps=[stamps[id(row)] for row in batch] if config.summary_input_stamps else None, **options,
        )

    nonce = "f0" * 16
    code = f"k={nonce[:6]}"
    full, _ = serialize(rows, budget_tokens=20_000)
    baseline, _ = serialize(rows, budget_tokens=20_000, previews=False)
    coded_base = escalation._add_stamp_codes(baseline, baseline.label_ends, 0, code)
    charge = stamped_leaf_cost(config, stamps, reserve_user_tag=True)
    selection = sum(map(charge, rows))
    # Leave enough room for the preview if the label codes are omitted.
    budget = max(selection, count(full), count(coded_base), count(baseline) + count(preview))
    assert config.leaf_chunk_tokens < selection <= budget
    if mode == "roomy":
        coded_full = escalation._add_stamp_codes(full, full.label_ends, 0, code)
        budget = max(budget, count(coded_full), count(coded_base) + count(preview))
    config.summary_input_stamps = mode != "stamps-off"

    requests = []

    def provider(*, messages, **kwargs):
        requests.append(messages[1]["content"].split("\n", 1)[1].rsplit("\n", 1)[0])
        body = (
            "The synthetic record describes a saved tool result with a first section and a last section. "
            "The next user message asks to use that result.\nExpand for details about: saved result"
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=f'<lcm-summary nonce="{nonce}">\n{body}\n</lcm-summary>',
        ))])

    monkeypatch.setattr(escalation, "secrets", SimpleNamespace(token_hex=lambda _: nonce))
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", SimpleNamespace(call_llm=provider))
    result = engine_module.summarize_leaf_chunk_with_rescue(
        rows, config=config, focus_topic=None, circuit_breaker=None, spend_guard=None, serialize=serialize,
        leaf_target_tokens=lambda _: 200, next_rescue_chunk=lambda *args, **kwargs: [],
        primary_route=lambda: "probe-route", retry_worthy=lambda _: False,
        hidden_summary_budget=budget, hidden_summary_route="probe-route",
    )
    assert result.attempts == 1 and result.level == 1
    sent, = requests
    if mode == "stamps-off":
        # Legacy larger-try transcript on a2c796f07, including the saved preview.
        expected = (
            f"[USER]: {question}\n\n[ASSISTANT]: reading\n[Tool calls:\n  read({{}})\n]\n\n"
            f"[TOOL RESULT probe-call]: {placeholder}{preview}\n\n[USER]: {later}"
        )
        assert sent.encode() == expected.encode()
    else:
        assert sent.count(f" · {code}]: ") == len(rows)
        print(f"{mode}: budget={budget} sent={count(sent)} coded_no_preview={count(coded_base)}")
        assert count(sent) <= budget
        # When it is tight, the one preview is shortened to the room (#4000): its start and its end stay.
        assert "[preview: Saved opening." in sent and "Saved closing.]" in sent
        assert (" … " in sent) == (mode == "tight")
