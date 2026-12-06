"""#3102 merge controls: two distinct same-text deliveries of a recovered block keep two stored copies.

Test-only regression guards from the parked shape-1 work (#3387). Each cell pins today's copy count, by content
digest, for a shape in which a receipt-identity change could merge two deliveries into one companion copy. A
future identity-based design for #3102 must keep these counts. The host UID switch is inert in these cells
because the harness has no host state.db.
"""

from contextlib import contextmanager
from copy import deepcopy

import pytest

from hermes_lcm import engine as engine_module, sidecar_ingest
from hermes_lcm.config import LCMConfig
from tests.invariants.test_p0_sidecar_ingest import (
    BLOCK,
    SESSION,
    X,
    _engine,
    _user,
)
from tests.invariants.test_p0_sidecar_ingest import host_uid as host_uid
from tests.invariants.test_p0_sidecar_ingest_r2 import _rebind
from tests.invariants.test_r4_host_user_replay import _todo
from tests.test_compression_boundary import _stub_summarizer, _turn

CONV = "synthetic-sidecar-conversation"


def _copies(engine):
    return engine._store.connection.execute(
        "SELECT COUNT(*) FROM messages WHERE session_id GLOB ? AND content = ?",
        (f"{sidecar_ingest.SIDECAR_SESSION_PREFIX}*", BLOCK),
    ).fetchone()[0]


@contextmanager
def _compression_engine(tmp_path, monkeypatch):
    monkeypatch.setattr(engine_module, "summarize_with_escalation", _stub_summarizer())
    engine = engine_module.LCMEngine(
        config=LCMConfig(
            database_path=str(tmp_path / "lcm.db"),
            fresh_tail_count=6,
            leaf_chunk_tokens=400,
            large_output_externalization_path=str(tmp_path / "ext"),
        ),
        hermes_home=str(tmp_path / "home"),
    )
    try:
        engine.on_session_start("S0", platform="acp", context_length=200_000)
        yield engine
    finally:
        engine.shutdown()


def _history(engine):
    host = []
    for i in range(1, 13):
        host.extend(_turn(i))
        engine.ingest(deepcopy(host))
    return host


# Distinct-delivery controls, including inherited fallback behavior.
def ctl_l0_two_rows_one_view(tmp_path, _monkeypatch):
    with _engine(tmp_path) as engine:
        row = {"role": "user", "content": X, "api_content": BLOCK}
        engine.ingest([row, _assistant("r"), dict(row)])
        return [_copies(engine)]


def ctl_l2_new_session_new_delivery(tmp_path, _monkeypatch, stamped):
    first = {"role": "user", "content": X, "api_content": BLOCK}
    second = dict(first)
    if stamped:
        first["timestamp"], second["timestamp"] = 1_700_000_001, 1_700_000_777
    with _engine(tmp_path) as engine:
        engine.ingest([first])
        trace = [_copies(engine)]
        _rebind(
            engine, "rotated-1", CONV
        )  # the host starts a fresh transcript: no replay
        engine.ingest([second])
        trace.append(_copies(engine))
        return trace


def ctl_l4_refreshed_alias_vs_new_delivery(tmp_path, _monkeypatch):
    """Annotating the earlier twin shifts A to ordinal 1 during foreground ingest.

    At the off-current end, stamped A lacks api_content and new unstamped B
    carries the same block for the first time.
    """
    go = "go"
    with _engine(tmp_path) as engine:
        u1 = {"role": "user", "content": go}
        uA = {"role": "user", "content": go, "api_content": BLOCK + "\n\n" + go}
        engine.ingest([u1, _assistant("a1"), uA, _assistant("a2")])
        trace = [_copies(engine)]
        u1x = dict(u1, content=go + "\n\n" + _todo("Synthetic annotation"))
        engine.ingest([u1x, _assistant("a1"), uA, _assistant("a2")])
        trace.append(_copies(engine))
        uB = {"role": "user", "content": go}
        engine.ingest(
            [u1x, _assistant("a1"), uA, _assistant("a2"), uB, _assistant("a3")]
        )
        trace.append(_copies(engine))
        _rebind(engine, "foreground", "new-conversation")
        uA_end = {"role": "user", "content": go, "timestamp": 1_700_000_050}
        uB_end = dict(uB, api_content=BLOCK + "\n\n" + go)
        engine.on_session_end(
            SESSION,
            [
                u1x,
                _assistant("a1"),
                uA_end,
                _assistant("a2"),
                uB_end,
                _assistant("a3"),
                _assistant("final"),
            ],
        )
        trace.append(_copies(engine))
        trace.append(engine._sidecar_recovery_failures[0])
        return trace


def ctl_l3_sibling_first_carrier_in_view(tmp_path, _monkeypatch):
    """Sibling of L3 with the first 'go' carrier still in the end view (no compaction of it): want 2."""
    go = "go"
    with _engine(tmp_path) as engine:
        host = [
            {"role": "user", "content": go, "api_content": BLOCK + "\n\n" + go},
            {"role": "assistant", "content": "ok"},
        ]
        engine.ingest(deepcopy(host))
        trace = [_copies(engine)]
        host += [{"role": "user", "content": go}, {"role": "assistant", "content": "z"}]
        engine.ingest(deepcopy(host))
        late = deepcopy(host)
        late[2]["api_content"] = BLOCK + "\n\n" + go
        engine.on_session_end(SESSION, late)
        trace.append(_copies(engine))
        return trace


def _assistant(content):
    return {"role": "assistant", "content": content}


def _fast_route(engine):
    return (
        "fast"
        if (engine._compress_commit_proof or {}).get("end_consumed")
        else "not-fast"
    )


# F1: off-current, same-text twins
def cell_f1(tmp_path, _monkeypatch, a_stamp=1_700_000_001, b_stamp=1_700_000_002):
    with _engine(tmp_path) as engine:
        A = {"role": "user", "content": X, "api_content": BLOCK}
        B = {"role": "user", "content": X}
        if a_stamp is not None:
            A["timestamp"] = a_stamp
        if b_stamp is not None:
            B["timestamp"] = b_stamp
        engine.ingest([A, _assistant("a1"), B, _assistant("a2")])
        trace = [_copies(engine)]
        _rebind(engine, "foreground", "new-conversation")
        engine.on_session_end(SESSION, [dict(B, api_content=BLOCK)])
        trace.append(_copies(engine))
        return trace


def cell_f1_late_stamped_twin(tmp_path, _monkeypatch):
    """The late stamp belongs to a distinct same-text delivery in this cell."""
    with _engine(tmp_path) as engine:
        A = {"role": "user", "content": X, "api_content": BLOCK}
        engine.ingest([A])
        trace = [_copies(engine)]
        _rebind(engine, "foreground", "new-conversation")
        B = {
            "role": "user",
            "content": X,
            "api_content": BLOCK,
            "timestamp": 1_700_000_009,
        }
        engine.on_session_end(SESSION, [B, _assistant("final")])
        trace.append(_copies(engine))
        return trace


# F2: fast end, aliasing and exchange
def cell_f2_alias(tmp_path, monkeypatch):
    with _compression_engine(tmp_path, monkeypatch) as engine:
        go = "go"
        host = _history(engine)
        host += [
            {"role": "user", "content": go},
            _assistant("x1"),
            {"role": "user", "content": go},
            _assistant("x2"),
        ]
        engine.ingest(deepcopy(host))
        trace = [_copies(engine)]
        p, q = len(host) - 4, len(host) - 2
        alias = deepcopy(host)
        alias[q] = alias[p]  # one row object at both positions (replay-only compress)
        engine.compress(alias, force=True)
        late = deepcopy(host)
        for k in (p, q):
            late[k]["api_content"] = BLOCK + "\n\n" + go
        engine.on_session_end("S0", late)
        trace += [_fast_route(engine), _copies(engine)]
        return trace


def cell_f2_exchange(tmp_path, monkeypatch, a_stamp):
    with _compression_engine(tmp_path, monkeypatch) as engine:
        go = "go"
        host = _history(engine)
        A = {"role": "user", "content": go, "api_content": BLOCK + "\n\n" + go}
        if a_stamp is not None:
            A["timestamp"] = a_stamp
        B = {"role": "user", "content": go, "timestamp": 1_700_000_002}
        host += [A, _assistant("x1"), B, _assistant("x2")]
        engine.ingest(deepcopy(host))
        trace = [_copies(engine)]
        p, q = len(host) - 4, len(host) - 2
        engine.compress(deepcopy(host), force=True)
        late = deepcopy(host)
        late[p] = dict(
            B, api_content=BLOCK + "\n\n" + go
        )  # B's first sight, at A's position
        late[q] = {k: v for k, v in A.items() if k != "api_content"}
        engine.on_session_end("S0", late)
        trace += [_fast_route(engine), _copies(engine)]
        return trace


# F3: L3 with SQLite busy at the fast-end sidecar write


# F4a: rollback after a P3 hit; child L4-shaped control
def _rotate_carrier_to_child(engine, *, twin_session=None):
    host = _history(engine)
    u = dict(_turn(13)[0])
    u["api_content"] = BLOCK + "\n\n" + u["content"]
    host.append(u)
    engine.ingest(deepcopy(host))
    trace = [_copies(engine)]
    pre = deepcopy(host)
    out = engine.compress(deepcopy(host), force=True)
    engine.on_session_end("S0", pre)
    trace.append(_copies(engine))
    engine.on_session_start(
        "S1", boundary_reason="compression", old_session_id="S0", platform="acp"
    )
    if twin_session is not None:
        # A stored twin outside the replay view still makes the carrier ambiguous.
        engine._store.append(
            twin_session,
            _user(u["content"]),
            conversation_id=engine._conversation_id,
        )
    host = [dict(r) for r in out] + [_turn(13)[1]]
    engine.ingest(deepcopy(host))
    trace.append(_copies(engine))
    return host, u, trace


# F4b: legacy null receipts


# three-session P3 control


@pytest.mark.parametrize(
    "stamp_b", [1_700_000_002, 1_700_000_001, None],
    ids=["distinct-stamps", "same-stamp", "unstamped"],
)
def test_swapped_same_text_twins_after_rotation(tmp_path, monkeypatch, stamp_b):
    with _compression_engine(tmp_path, monkeypatch) as engine:
        host = _history(engine)
        a = {"role": "user", "content": "go", "api_content": BLOCK + "\n\ngo"}
        b = {"role": "user", "content": "go"}
        if stamp_b is not None:
            a["timestamp"], b["timestamp"] = 1_700_000_001, stamp_b
        host += [a, _assistant("reply A"), b, _assistant("reply B")]
        engine.ingest(deepcopy(host))
        trace = [_copies(engine)]
        child = deepcopy(engine.compress(deepcopy(host), force=True))
        engine.on_session_end("S0", deepcopy(host))
        trace.append(_copies(engine))
        engine.on_session_start(
            "S1", boundary_reason="compression", old_session_id="S0", platform="acp"
        )
        first, second = [i for i, row in enumerate(child) if row.get("content") == "go"]
        child[first] = dict(b, api_content=a["api_content"])
        child[second] = {key: value for key, value in a.items() if key != "api_content"}
        child.append(_assistant("after rotation"))
        engine.ingest(child)
        trace.append(_copies(engine))
        assert trace == [1, 1, 2]


@pytest.mark.parametrize(
    ("twin_session", "after"),
    [
        pytest.param("S1", [1, 1, 2, 2], id="active-session-twin"),
        pytest.param("unrelated", [1, 1, 2, 2], id="same-conversation-twin"),
    ],
)
def test_same_text_twin_outside_the_carrier_session(tmp_path, monkeypatch, twin_session, after):
    with _compression_engine(tmp_path, monkeypatch) as engine:
        host, _, trace = _rotate_carrier_to_child(engine, twin_session=twin_session)
        host.extend(_turn(14))
        engine.ingest(deepcopy(host))
        trace.append(_copies(engine))
        assert trace == after


@pytest.mark.parametrize(
    ("run_cell", "args", "after"),
    [
        pytest.param(cell_f1, (), [1, 2], id="F1-stamped-twins-shortened-view"),
        pytest.param(cell_f1, (None,), [1, 2], id="F1-unstamped-and-stamped-twins"),
        pytest.param(cell_f1_late_stamped_twin, (), [1, 2], id="F1-late-stamped-twin"),
        pytest.param(cell_f2_alias, (), [0, "fast", 2], id="F2-aliased-row-object"),
        pytest.param(cell_f2_exchange, (1_700_000_001,), [1, "fast", 2], id="F2-stamped-twins-exchanged"),
        pytest.param(cell_f2_exchange, (None,), [1, "fast", 2], id="F2-mixed-twins-exchanged"),
        pytest.param(ctl_l0_two_rows_one_view, (), [2], id="L0-two-rows-one-view"),
        pytest.param(ctl_l2_new_session_new_delivery, (True,), [1, 2], id="L2-new-session-stamped"),
        pytest.param(ctl_l2_new_session_new_delivery, (False,), [1, 2], id="L2-new-session-unstamped"),
        pytest.param(ctl_l3_sibling_first_carrier_in_view, (), [1, 2], id="L3s-first-carrier-in-view"),
        pytest.param(ctl_l4_refreshed_alias_vs_new_delivery, (), [1, 1, 1, 2, 0], id="L4-alias-shaped-view"),
    ],
)
def test_merge_control(tmp_path, monkeypatch, run_cell, args, after):
    assert run_cell(tmp_path, monkeypatch, *args) == after


@pytest.mark.parametrize(
    "shape", ["trailing-space", "model-switch-prefix", "child-replacement", "host-extra", "host-extra-reversed",
              "new-host-id"],
)
@pytest.mark.parametrize("stamp", ["different", "same", "unstamped"])
def test_second_same_text_delivery_after_rotation(tmp_path, monkeypatch, shape, stamp):
    """A second delivery that reconciliation can map onto the first carrier's stored row keeps its own copy."""
    with _compression_engine(tmp_path, monkeypatch) as engine:
        host = _history(engine)
        a = {"role": "user", "content": "go " if shape == "trailing-space" else "go", "timestamp": 1_700_000_001}
        if shape == "model-switch-prefix":
            a["content"] = "[Note: model was just switched from X to Y]\n\ngo"
        b = {"role": "user", "content": "go", "timestamp": 1_700_000_002 if stamp == "different" else 1_700_000_001}
        if stamp == "unstamped":
            del a["timestamp"], b["timestamp"]
        a["api_content"] = BLOCK + "\n\n" + a["content"]
        if shape == "new-host-id":
            a["platform_message_id"], b["platform_message_id"] = "synthetic-a", "synthetic-b"
            host.append(a)
        else:
            host.extend([a, _assistant("reply A")])
        if shape in ("trailing-space", "model-switch-prefix"):
            host.extend([b, _assistant("reply B")])
        engine.ingest(deepcopy(host))
        child = deepcopy(engine.compress(deepcopy(host), force=True))
        engine.on_session_end("S0", deepcopy(host))
        assert _copies(engine) == 1
        engine.on_session_start("S1", platform="acp", old_session_id="S0", boundary_reason="compression")
        positions = [i for i, row in enumerate(child) if row.get("content") in ("go", a["content"])]
        delivery_b = dict(b, api_content=BLOCK + "\n\ngo")
        stripped_a = {key: value for key, value in a.items() if key != "api_content"}
        stripped_a["content"] = "go"
        if shape in ("trailing-space", "model-switch-prefix"):
            first, second = positions
            child[first], child[second] = delivery_b, stripped_a
        elif shape in ("child-replacement", "new-host-id"):
            child[positions[0]] = delivery_b
        elif shape == "host-extra":
            child[positions[0]:positions[0] + 1] = [stripped_a, delivery_b]
        else:
            child[positions[0]:positions[0] + 1] = [delivery_b, stripped_a]
        child.append(_assistant("after rotation"))
        engine.ingest(child)
        assert _copies(engine) == 2
