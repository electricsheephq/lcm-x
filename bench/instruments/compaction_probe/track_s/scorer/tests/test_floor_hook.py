import hashlib
import json
import logging
import os
import re
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from types import ModuleType, SimpleNamespace

import fixtures as fx
import pytest
import test_fixed_load
from test_eval2_harness import TRACK
from test_fixed_load import replay as replay

sys.path.insert(0, str(TRACK / "s2"))
from s2lib import floor  # noqa: E402


@pytest.fixture
def product(monkeypatch):
    def boundary(raw, *, fresh_tail_count, fresh_tail_max_tokens):
        assert fresh_tail_max_tokens == 24_000
        tail = raw[-fresh_tail_count:]
        return SimpleNamespace(count=len(tail), tokens=sum(len(row["content"]) for row in tail))

    for name, attrs in {
        "hermes_lcm": {"__path__": []},
        "hermes_lcm.fresh_tail": {"resolve_fresh_tail_boundary": boundary},
        "hermes_lcm.summary_prefix": {"_LCM_SUMMARY_PART_HEADER_RE": re.compile(r"\[Recent Summary \(d0, node 1\)\]\n")},
    }.items():
        module = ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    return SimpleNamespace(fresh_tail_count=2, fresh_tail_max_tokens=24_000,
                           proactive_recall_enabled=False, proactive_recall_budget_tokens=23)


def test_floor_parts_and_controls(product):
    summary = dict(role="assistant", content=test_fixed_load.SUMMARY)
    view = [dict(summary), dict(role="user", content="skip"), summary, dict(role="user", content="xyz")]
    m = SimpleNamespace(tokens=SimpleNamespace(count_message_tokens=lambda msg: len(msg["content"])))
    args = (dict(role="system", content="abcd"), view, product)
    original = floor.min_fill(*args, 0, m)
    assert original == dict(system_tokens=4, fixed_load_tokens=0, protected_tail_tokens=3,
                            protected_tail_messages=1, recall_reserve_tokens=0, min_achievable_fill_tokens=7,
                            floor_kind=floor.FLOOR_KIND, proof_withheld=[])
    summary["content"] += "x" * 10_000
    assert floor.min_fill(*args, 0, m) == original
    assert floor.min_fill(*args, 11, m)["min_achievable_fill_tokens"] == 18
    product.proactive_recall_enabled = True
    assert floor.min_fill(*args, 11, m)["min_achievable_fill_tokens"] == 41


@pytest.mark.parametrize(("role", "content"), [
    ("user", "Quote: " + test_fixed_load.SUMMARY),
    ("assistant", test_fixed_load.SUMMARY.split("\n")[0] + "\n"),
    ("tool", test_fixed_load.SUMMARY),
])
def test_noncarrier_does_not_cut_tail(product, role, content):
    view = [dict(role="assistant", content=test_fixed_load.SUMMARY),
            dict(role="user", content="abc"), dict(role=role, content=content)]
    m = SimpleNamespace(tokens=SimpleNamespace(count_message_tokens=lambda row: len(row["content"])))
    got = floor.min_fill(dict(role="system", content=""), view, product, 0, m)
    assert (got["protected_tail_messages"], got["protected_tail_tokens"]) == (2, 3 + len(content))


@pytest.mark.parametrize(("view", "enabled", "threshold", "reasons"), [
    ([dict(role="user", content="abc"), dict(role="tool", content="x" * 10_001)], True, None,
     ["tail_tool_result_may_stub"]),
    # The engine stubs only above the threshold, on content tokens; message overhead does not count.
    ([dict(role="user", content="abc"), dict(role="tool", content="x" * 10_000)], True, None, []),
    ([dict(role="tool", content="abcd")], True, 3, ["tail_tool_result_may_stub"]),
    ([dict(role="tool", content="abcd")], False, 3, []),
    ([dict(role="tool", content="abcd")], "no-externalization", 3, []),
    ([dict(role="tool", content="xxxx"), dict(role="user", content="a"), dict(role="user", content="b")], True, 3, []),
    ([dict(role="assistant", content="Objective\n\n" + test_fixed_load.SUMMARY)], False, None,
     ["tail_row_carries_summary"]),
    ([dict(role="user", content="Objective\n\n" + test_fixed_load.SUMMARY), dict(role="tool", content="xxxx")], True, 3,
     ["tail_row_carries_summary", "tail_tool_result_may_stub"]),
], ids=["default-cutoff", "at-cutoff", "configured-cutoff", "disabled", "externalization-off", "outside-tail",
        "objective", "both"])
def test_floor_withholds_proof_for_shrinkable_tail(tmp_path, product, view, enabled, threshold, reasons):
    product.large_output_active_replay_stubbing_enabled = bool(enabled)
    product.large_output_externalization_enabled = enabled is True
    if threshold is not None:
        product.large_output_active_replay_stub_threshold_tokens = threshold
    # Message tokens carry an overhead the engine's content check does not count.
    m = SimpleNamespace(tokens=SimpleNamespace(count_message_tokens=lambda row: len(row["content"]) + 4,
                                               count_tokens=len))
    parts = floor.min_fill(dict(role="system", content=""), view, product, 0, m)
    assert parts["protected_tail_tokens"] == sum(len(row["content"]) for row in view[-2:])  # the fixture's boundary
    event = dict.fromkeys(floor.G1_FIELDS)
    event.update(event=0, row_index=0, tokens_at_trigger=100_000, sweep_this_event=True, summariser_calls=[])
    run = SimpleNamespace(dir=tmp_path, engine=SimpleNamespace(_last_threshold_full_sweep=dict(depth_target_tokens=0)))
    floor.append_event(run, event, parts)
    record = json.loads((tmp_path / "min-fill.jsonl").read_text())
    assert record["proof_withheld"] == reasons
    assert record["target_at_or_above_min_fill"] is (None if reasons else False)


@pytest.fixture
def floor_replay(replay, product, monkeypatch):
    runner, run = replay
    logger = logging.getLogger("hermes_lcm")
    original_level = logger.level
    monkeypatch.setattr(logger, "handlers", logger.handlers.copy())
    monkeypatch.setattr(runner, "logging", SimpleNamespace(FileHandler=lambda path: logging.NullHandler(),
                                                           getLogger=logging.getLogger, INFO=logging.INFO))

    class Engine(test_fixed_load.FakeEngine):
        _config = product
        _last_threshold_full_sweep = {}
        pressure_yield = False

        def __init__(self, db, sid):
            super().__init__(db, sid)
            with closing(sqlite3.connect(db)) as conn, conn:
                for column in ("tool_call_id", "tool_calls", "tool_name"):
                    conn.execute(f"ALTER TABLE messages ADD COLUMN {column} TEXT")
                conn.execute("INSERT INTO messages (store_id, role, content, session_id) VALUES (1, 'user', 'pre', ?)",
                             (sid,))

        def compress(self, view, **kwargs):
            if not self.calls:
                if self.pressure_yield:
                    logging.getLogger("hermes_lcm.engine").warning(
                        "LCM fresh tail yielded under sustained pressure (%d blocked observation(s))", 2)
                self._last_threshold_full_sweep = dict(depth_target_tokens=100, fixed_load_tokens=12,
                                                       depth_target_met=False, stop_reason="soft_target_reached",
                                                       whole_prompt_tokens_after=205)
                runner.seam.CALLS.extend([dict(error="stub error"), dict(error=None)])
            with closing(sqlite3.connect(self.db)) as conn, conn:
                conn.execute("UPDATE messages SET content = 'post'")
            return super().compress(view, **kwargs)

    monkeypatch.setattr(test_fixed_load, "FakeEngine", Engine)
    tokens = SimpleNamespace(count_message_tokens=lambda row: len(row["content"]),
                             count_messages_tokens=test_fixed_load.view_tokens, count_tokens=len,
                             _get_encoder=lambda: None)
    config = runner.seam.load_engine(None).config
    monkeypatch.setattr(runner.seam, "load_engine", lambda arm: SimpleNamespace(tokens=tokens, config=config))
    yield runner, run, Engine
    logger.setLevel(original_level)


def test_driver_writes_sidecar_without_changing_receipts(floor_replay, tmp_path, monkeypatch):
    runner, run, _ = floor_replay
    args = ("probes", "--fixed-load-tokens", "7")
    out = Path("declared/fixture/seed-1/1")

    def receipts():
        paths = [out / "summary.json", *(path for path in (out / "continuity").rglob("*") if path.is_file())]
        return {str(path.relative_to(out)): path.read_bytes() for path in paths}

    with monkeypatch.context() as no_product:
        no_product.delitem(sys.modules, "hermes_lcm")
        assert runner.floor.before_event(None, []) is None
    run(*args)
    files = receipts()
    floor_disabled = tmp_path / "floor-disabled"
    floor_disabled.mkdir()
    with monkeypatch.context() as disabled:
        disabled.chdir(floor_disabled)
        disabled.setattr(runner.floor, "before_event", lambda *args: None)
        run(*args)
        disabled_files = receipts()
        assert not (out / "min-fill.jsonl").exists()
    assert files == disabled_files
    got = runner.jlines(out / "min-fill.jsonl")
    events = json.loads(files["summary.json"])["events"]
    assert len(got) == len(events) >= 2
    assert {name for name in files if name.startswith("continuity/")} == {
        f"continuity/event-{event['event']}.json" for event in events
    }
    for receipt, event in zip(got, events):
        assert "min_achievable_fill_tokens" not in event
        assert all(receipt[key] == event[key] for key in ("event", "row_index", *floor.G1_FIELDS))
        assert receipt["proof_withheld"] == []
    before = hashlib.sha256(b'["user","pre",null,null,null]\n').hexdigest()
    assert got[0]["messages_sha256"] == got[0]["messages_sha256_raw"] == before
    assert got[0]["summariser_calls"] == dict(total=2, errored=1)
    assert (got[0]["depth_target_tokens"], got[0]["engine_fixed_load_tokens"], got[0]["fixed_load_tokens"]) == (100, 12, 7)
    assert got[0]["target_at_or_above_min_fill"] is False
    assert all("messages_sha256" not in record and "messages_sha256_raw" not in record
               and record["depth_target_tokens"] is None
               and record["engine_fixed_load_tokens"] is None for record in got[1:])


def test_pressure_yield_withholds_proof_for_only_the_current_event(floor_replay):
    runner, run, engine = floor_replay
    engine.pressure_yield = True
    run("probes")
    first, *later = runner.jlines(Path("default/fixture/seed-1/1/min-fill.jsonl"))
    assert first["min_achievable_fill_tokens"] > first["depth_target_tokens"]
    assert first["proof_withheld"] == ["pressure_yield_armed"]
    assert first["target_at_or_above_min_fill"] is None
    assert later and all(record["proof_withheld"] == [] for record in later)


def test_event0_digest_matches_arms_and_detects_one_byte(tmp_path, product):
    def placeholder(payload, stamp, nonce):
        digest = hashlib.sha256(payload.encode()).hexdigest()[:12]
        ref = f"{stamp}_lookup_v2_{digest}_{nonce}.json"
        return ('[Externalized tool output: tool=lookup_v2; tool_call_id=call; chars=100004; bytes=100004; '
                f'read it with lcm_expand(externalized_ref="{ref}"); ref={ref}]')

    db = tmp_path / "store.db"
    payload = "x" * 100_004
    content_a = placeholder(payload, "20261201_221032", "18e383a074bb8230")
    content_b = placeholder(payload, "20261202_093021", "18e3d8683d2c6850")
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE messages (store_id INTEGER PRIMARY KEY, session_id, role, content, "
                     "tool_call_id, tool_calls, tool_name, timestamp)")
        for arm, time, content in [("a", 1, content_a), ("b", 2, content_b)]:
            conn.execute("INSERT INTO messages VALUES (NULL, ?, 'assistant', '', NULL, 'call', NULL, ?)", (arm, time))
            conn.execute("INSERT INTO messages VALUES (NULL, ?, 'tool', ?, 'call', NULL, 'lookup', ?)",
                         (arm, content, time))
            conn.execute("INSERT INTO messages VALUES (NULL, ?, 'user', 'value', NULL, NULL, NULL, ?)", (arm, time))
    run = SimpleNamespace(engine=SimpleNamespace(_config=product), args=SimpleNamespace(fixed_load_tokens=0),
                          sysmsg=dict(role="system", content=""), db=db, sid="a", events=[],
                          m=SimpleNamespace(tokens=SimpleNamespace(count_message_tokens=lambda msg: len(msg["content"]))))
    first = floor.before_event(run, [])
    run.sid = "b"
    second = floor.before_event(run, [])
    assert first["messages_sha256"] == second["messages_sha256"]
    assert floor.messages_sha256(db, "a") == first["messages_sha256"]
    assert first["messages_sha256_raw"] != second["messages_sha256_raw"]
    changed_payload = placeholder("y" + payload[1:], "20261202_093021", "18e3d8683d2c6850")
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE messages SET content = ? WHERE session_id = 'b' AND role = 'tool'", (changed_payload,))
    assert first["messages_sha256"] != floor.before_event(run, [])["messages_sha256"]
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE messages SET content = ? WHERE session_id = 'b' AND role = 'tool'", (content_b,))
        conn.execute("UPDATE messages SET content = 'Value' WHERE session_id = 'b' AND role = 'user'")
    assert first["messages_sha256"] != floor.before_event(run, [])["messages_sha256"]


@pytest.mark.parametrize("ref_stub", ["call+7", "payload_user_" + "s" * 50, "lookup_v2"])
@pytest.mark.parametrize("head", [
    "[Externalized tool output: tool=lookup_v2; tool_call_id=call; chars=100004; "
    'read it with lcm_expand(externalized_ref="{ref}"); ',
    "[Externalized LCM ingest payload: kind=raw; field=content; chars=100004; bytes=100004; ",
    '[Externalized payload: kind=raw_payload; role=user; preview="a ] b"; ',
], ids=["tool-output", "ingest-payload", "preview-with-bracket"])
def test_digest_normalizes_every_minted_ref_shape(head, ref_stub):
    def placeholder(stamp, nonce, digest="abcdefabcdef"):
        ref = f"{stamp}_{ref_stub}_{digest}_{nonce}.json"
        return head.format(ref=ref) + f"ref={ref}]"
    norm = lambda text: floor._EXTERNALIZED_REF.sub(floor._without_ref_times, text)  # noqa: E731
    first, second = placeholder("20261201_221032", "18e383a0"), placeholder("20261202_093021", "18e3d868")
    assert first != second and norm(first) == norm(second)
    assert norm(placeholder("20261201_221032", "18e383a0", "abcdefabcde0")) != norm(first)


def test_digest_leaves_text_that_only_imitates_a_placeholder():
    def text(name):
        return f"Docs: [Externalized payload: example] (literal filename; ref=20261201_221032_x_abcdefabcdef_{name}.json]"
    norm = lambda value: floor._EXTERNALIZED_REF.sub(floor._without_ref_times, value)  # noqa: E731
    assert norm(text("ff")) == text("ff") and norm(text("ff")) != norm(text("ee"))


def _norm(text):
    return floor._EXTERNALIZED_REF.sub(floor._without_ref_times, text)


def _tool_output(stamp, nonce, stub="S1-CALL00001", digest="abcdefabcdef"):
    ref = f"{stamp}_{stub}_{digest}_{nonce}.json"
    return (f"[Externalized tool output: tool=lookup; tool_call_id={stub}; chars=100004; bytes=100004; "
            f'read it with lcm_expand(externalized_ref="{ref}"); ref={ref}]')


def test_digest_normalizes_json_escaped_read_hints():
    # List-shaped content is stored as JSON text, so the read hint's quotes arrive escaped.
    first, second = (json.dumps([dict(type="text", text=_tool_output(stamp, nonce))])
                     for stamp, nonce in (("20261201_221032", "18e3"), ("20261202_093021", "18e4")))
    assert first != second and _norm(first) == _norm(second)
    assert "20261201_221032" not in _norm(first)
    changed = json.dumps([dict(type="text", text=_tool_output("20261201_221032", "18e3", digest="abcdefabcde0"))])
    assert _norm(changed) != _norm(first)


def test_digest_keeps_slash_refs_that_the_product_cannot_read():
    # The product's ref reader refuses "/" in a ref, so such text is not a minted placeholder: keep its bytes.
    def doc(name):
        return f"[Externalized payload: literal; ref=20261201_221032_examples/demo_abcdefabcdef_{name}.json]"
    assert _norm(doc("ff")) == doc("ff") and _norm(doc("ff")) != _norm(doc("ee"))


def test_digest_normalizes_a_stub_with_interior_spaces():
    first, second = (_tool_output(stamp, nonce, stub="call 7") for stamp, nonce in
                     (("20261201_221032", "18e3"), ("20261202_093021", "18e4")))
    assert _norm(first) == _norm(second) and "20261201_221032" not in _norm(first)


def test_digest_normalizes_refs_inside_tool_call_arguments(tmp_path):
    def ingest_ref(stamp, nonce):
        return (f"[Externalized LCM ingest payload: kind=raw; field=arguments.body; chars=90000; bytes=90000; "
                f"ref={stamp}_payload_assistant_abcdefabcdef_{nonce}.json]")
    db = tmp_path / "store.db"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE messages (store_id INTEGER PRIMARY KEY, session_id, role, content, "
                     "tool_call_id, tool_calls, tool_name)")
        for arm, stamp, nonce in (("a", "20261201_221032", "18e3"), ("b", "20261202_093021", "18e4")):
            calls = json.dumps([dict(id="c1", function=dict(name="write", arguments=json.dumps(
                dict(body=ingest_ref(stamp, nonce)))))])
            conn.execute("INSERT INTO messages VALUES (NULL, ?, 'assistant', '', NULL, ?, NULL)", (arm, calls))
    first, second = floor._message_digests(db, "a"), floor._message_digests(db, "b")
    assert first["messages_sha256"] == second["messages_sha256"]
    assert first["messages_sha256_raw"] != second["messages_sha256_raw"]


@pytest.mark.parametrize("content", [
    [dict(type="text", text={"value": "x" * 40})],
    [dict(type="output_text", text="x" * 40)],
], ids=["nested-text-value", "output-text"])
def test_stub_check_counts_list_content_and_never_raises(product, content):
    product.large_output_active_replay_stubbing_enabled = True
    product.large_output_externalization_enabled = True
    product.large_output_active_replay_stub_threshold_tokens = 30
    m = SimpleNamespace(tokens=SimpleNamespace(count_message_tokens=lambda row: 1, count_tokens=len))
    view = [dict(role="user", content="abc"), dict(role="tool", content=content, tool_call_id="c1")]
    parts = floor.min_fill(dict(role="system", content=""), view, product, 0, m)
    assert parts["proof_withheld"] == ["tail_tool_result_may_stub"]


def test_digest_head_never_crosses_an_escaped_bracket():
    def doc(name):
        return rf"[Externalized payload: example\] unrelated; ref=20261201_221032_x_abcdefabcdef_{name}.json]"
    assert _norm(doc("ff")) == doc("ff") and _norm(doc("ff")) != _norm(doc("ee"))


def _digests_for(tmp_path, rows):
    db = tmp_path / "store.db"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE messages (store_id INTEGER PRIMARY KEY, session_id, role, content, "
                     "tool_call_id, tool_calls, tool_name)")
        for arm, row in rows:
            conn.execute("INSERT INTO messages VALUES (NULL, ?, ?, ?, ?, ?, ?)", (arm, *row))
    return floor._message_digests(db, "a"), floor._message_digests(db, "b")


def test_digest_keeps_call_identity_fields_as_stored(tmp_path):
    # A placeholder-shaped tool_call_id is the call's identity: a change in it must still separate the pair.
    def literal(stamp):
        return f"[Externalized tool output: x; ref={stamp}_c_abcdefabcdef_ff.json]"
    first, second = _digests_for(tmp_path, [
        ("a", ("tool", "value", literal("20261201_221032"), None, "lookup")),
        ("b", ("tool", "value", literal("20261202_093021"), None, "lookup")),
    ])
    assert first["messages_sha256"] != second["messages_sha256"]


def test_digest_normalizes_a_twice_escaped_read_hint_in_tool_call_arguments(tmp_path):
    def calls(stamp, nonce):
        arguments = json.dumps(dict(body=_tool_output(stamp, nonce, stub="call+7")))
        return json.dumps([dict(id="c1", type="function", function=dict(name="write", arguments=arguments))])
    first, second = _digests_for(tmp_path, [
        ("a", ("assistant", "", None, calls("20261201_221032", "18e3"), None)),
        ("b", ("assistant", "", None, calls("20261202_093021", "18e4"), None)),
    ])
    assert first["messages_sha256"] == second["messages_sha256"]
    assert first["messages_sha256_raw"] != second["messages_sha256_raw"]


def test_stub_check_withholds_on_content_it_cannot_measure(product, monkeypatch):
    product.large_output_active_replay_stubbing_enabled = True
    product.large_output_externalization_enabled = True
    product.large_output_active_replay_stub_threshold_tokens = 10_000
    deep = [[["x"]]]

    def too_deep(*args, **kwargs):
        raise RecursionError("maximum recursion depth exceeded")  # what deep nesting raises on Python 3.11

    monkeypatch.setattr(floor.json, "dumps", too_deep)
    m = SimpleNamespace(tokens=SimpleNamespace(count_message_tokens=lambda row: 1, count_tokens=len))
    view = [dict(role="user", content="abc"), dict(role="tool", content=deep, tool_call_id="c1")]
    parts = floor.min_fill(dict(role="system", content=""), view, product, 0, m)
    assert parts["proof_withheld"] == ["tail_tool_result_may_stub"]


def real_product(tmp_path, code):
    if not all(os.environ.get(key) for key in ("S2_PRODUCT_WORKTREE", "S2_PRODUCT_SHA")):
        pytest.skip("S2_PRODUCT_WORKTREE and S2_PRODUCT_SHA are required")
    (home := tmp_path / "empty-home").mkdir()
    env = {key: value for key, value in os.environ.items() if not key.startswith(("LCM_", "HERMES_"))}
    env.update(HOME=str(home), HERMES_HOME=str(home), TRACK_S_OUT=str(tmp_path), TRACK_S_MATERIAL=str(tmp_path))
    setup = """
import json, runpy, sys
driver = sys.argv[1]
runner = runpy.run_path(driver)
try:
    m = runner["seam"].load_engine()
    m.tokens._encoder_ready = True
except ModuleNotFoundError as exc:
    if exc.name.startswith("hermes_lcm."):
        raise
    sys.exit(f"missing product dependency: {exc}")
"""
    result = subprocess.run([sys.executable, "-c", setup + code, str(TRACK / "s2/run_s_lcmx.py")],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    if result.stderr.startswith("missing product dependency:"):
        pytest.skip(result.stderr.strip())
    assert result.returncode == 0, result.stdout + result.stderr


def test_real_floor_keeps_tool_group(tmp_path):
    real_product(tmp_path, """
from types import SimpleNamespace
system = dict(role="system", content="Fixture instructions")
opener = dict(role="assistant", content="", tool_calls=[
    dict(id="call", type="function", function=dict(name="lookup", arguments="{}"))])
result = dict(role="tool", content="Fixture result", tool_call_id="call")
config = SimpleNamespace(fresh_tail_count=1, fresh_tail_max_tokens=1,
                         proactive_recall_enabled=False, proactive_recall_budget_tokens=0)
parts = runner["floor"].min_fill(system, [dict(role="user", content="Old"), opener, result], config, 0, m)
assert parts["protected_tail_messages"] == 2
assert parts["protected_tail_tokens"] == m.tokens.count_messages_tokens([opener, result])
assert parts["protected_tail_tokens"] > m.tokens.count_message_tokens(result)
""")


@pytest.mark.parametrize(("count", "cap"), [(0, 24000), (24, 0), (24, 24000)])
def test_real_floor_uses_engine_tail_cap(tmp_path, count, cap):
    real_product(tmp_path, f"""
from types import MethodType, SimpleNamespace
cls = m.engine.LCMEngine
config = SimpleNamespace(fresh_tail_count={count}, fresh_tail_max_tokens={cap},
                         proactive_recall_enabled=False, proactive_recall_budget_tokens=0)
engine = SimpleNamespace(_config=config, context_length=272000, _pressure_yield_tail_token_limit=0)
for name in ("_effective_fresh_tail_max_tokens", "_fresh_tail_boundary"):
    setattr(engine, name, MethodType(getattr(cls, name), engine))
view = [dict(role="user", content="word " * 9000)] * 30
run = SimpleNamespace(engine=engine, args=SimpleNamespace(fixed_load_tokens=0),
                      sysmsg=dict(role="system", content=""), m=m, events=[None])
parts = runner["floor"].before_event(run, view)
assert parts["protected_tail_tokens"] == engine._fresh_tail_boundary(view).tokens, parts
""")


def test_real_replay_records_floor_for_each_sweep(tmp_path, monkeypatch):
    material = tmp_path / "seed-1"
    material.mkdir()
    rows = [dict(id="system", turn=0, role="system", content="Synthetic instructions")]
    rows.extend(dict(id=str(index), turn=index // 2, role="user" if index % 2 else "assistant",
                     content=f"Fixture {index}: " + "words for compaction " * 50) for index in range(1, 21))
    fx.wl(material / "transcript.jsonl", rows)
    fx.wj(material / "facts.json", [])
    fx.wj(material / "material.manifest.json",
          dict(continuity=[], decision_checkpoint=dict(row_index=len(rows) - 1, tokens=2_000)))
    (env_file := tmp_path / "synthetic.env").write_text(
        "LCM_DEPTH_TARGET_RATIO=0.2\nLCM_CONTEXT_THRESHOLD=0.5\nLCM_FRESH_TAIL_COUNT=1\n"
        "LCM_EMBEDDINGS_ENABLED=false\nLCM_TEMPORAL_ROLLUPS_ENABLED=false\nLCM_SUMMARY_SPEND_MAX_CALLS=0\n")
    monkeypatch.setenv("S2_ARM_ENV_FILE", str(env_file))
    monkeypatch.delenv("S2_RUN_ROOT", raising=False)
    real_product(tmp_path, """
from pathlib import Path
marker = m.engine.LCMEngine._lcm_generated_marker
expected, carriers = {}, []
original = runner["Run"].event

def observe(run, view, *args, **kwargs):
    # The fixture has a one-message tail and no tool calls.
    summaries = [msg for msg in view if marker(msg) == "summary"]
    carriers.extend(summaries)
    raw = [] if summaries and view[-1] is summaries[-1] else view[-1:]
    expected[len(run.events)] = m.tokens.count_message_tokens(run.sysmsg) + 17 + m.tokens.count_messages_tokens(raw)
    return original(run, view, *args, **kwargs)

runner["Run"].event = observe
sys.argv = [driver, "--arm", "LCMX-env-file", "--seed", "1", "--lane", "fake", "--reader", "fake",
            "--full-stream", "--context-length", "1000", "--fixed-load-tokens", "17"]
runner["main"]()
assert carriers, "fixture did not see any engine summary carriers"
out = Path("lcmx-runs/LCMX-env-file/seed-1/1")
events = json.loads((out / "summary.json").read_text())["events"]
assert any(event["depth_target_active"] for event in events), events
recorded = {line["event"]: line for line in runner["jlines"](out / "min-fill.jsonl")}
assert set(recorded) == {event["event"] for event in events}
for event in events:
    receipt = recorded[event["event"]]
    assert receipt["min_achievable_fill_tokens"] == expected[event["event"]]
    assert receipt["floor_kind"] == "lower_bound_summary_prefix_excluded"
    assert isinstance(receipt["post_pass"]["frontier_nodes_by_depth"], dict)
    if event["depth_target_active"]:
        assert receipt["depth_target_tokens"] == 200
        assert receipt["target_at_or_above_min_fill"] == (200 >= expected[event["event"]])
""")


@pytest.mark.parametrize(("depths", "condensable"), [([2], False), ([3, 1, 0], False), ([1, 1], True), ([0, 2, 0], True)])
def test_post_pass_frontier_facts(tmp_path, depths, condensable):
    engine = SimpleNamespace(_summary_frontier_nodes=lambda: [SimpleNamespace(depth=d) for d in depths])
    facts = floor.post_pass(engine, {"summary_prefix_tokens_after": 900})
    counts = {str(d): depths.count(d) for d in sorted(set(depths))}
    assert facts == dict(summary_prefix_tokens_after=900, frontier_nodes_by_depth=counts, frontier_condensable=condensable)
    assert floor.post_pass(SimpleNamespace(), {}) == dict(summary_prefix_tokens_after=None,
                                                          frontier_nodes_by_depth=None, frontier_condensable=None)
