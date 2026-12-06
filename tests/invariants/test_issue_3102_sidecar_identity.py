"""Synthetic #3102 shape 1 traces, pinned to spec v3's exact After column.

The host UID switch is inert in these cells because the harness has no host state.db.
"""

import sqlite3
from contextlib import contextmanager
from copy import deepcopy

import pytest

from hermes_lcm import engine as engine_module, sidecar_ingest
from hermes_lcm.config import LCMConfig
from tests.invariants.test_p0_sidecar_ingest import (
    BLOCK,
    SESSION,
    X,
    _carrier,
    _engine,
    _user,
)
from tests.invariants.test_p0_sidecar_ingest import host_uid as host_uid
from tests.invariants.test_p0_sidecar_ingest_r2 import NEIGHBOUR, _rebind
from tests.invariants.test_r4_host_user_replay import _todo
from tests.test_compression_boundary import _stub_summarizer, _turn

CONV = "synthetic-sidecar-conversation"


def _sqlite_busy():
    error = sqlite3.OperationalError("database is locked")
    error.sqlite_errorcode = sqlite3.SQLITE_BUSY
    return error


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


def cell_c1_rebind(tmp_path, _monkeypatch, stamped=True):
    row = (
        _carrier(api_content=BLOCK)
        if stamped
        else {"role": "user", "content": X, "api_content": BLOCK}
    )
    with _engine(tmp_path) as engine:
        engine.ingest([row])
        trace = [_copies(engine)]
        _rebind(engine, "rotated-1", CONV)
        engine.ingest([dict(row), _user(NEIGHBOUR)])
        trace.append(_copies(engine))
        _rebind(engine, "rotated-2", CONV)
        engine.ingest([dict(row), _user(NEIGHBOUR), _user("third")])
        trace.append(_copies(engine))
        return trace


def cell_c2_compression_carried(tmp_path, monkeypatch):
    with _compression_engine(tmp_path, monkeypatch) as engine:
        host, _, trace = _rotate_carrier_to_child(engine)
        host.extend(_turn(14))
        engine.ingest(deepcopy(host))
        trace.append(_copies(engine))
        return trace


def cell_c3_ordinal_shift(tmp_path, monkeypatch):
    with _compression_engine(tmp_path, monkeypatch) as engine:
        dup = "Synthetic identical unstamped user row."
        host = _history(engine)
        host += [
            {"role": "user", "content": dup},
            {"role": "assistant", "content": "a1"},
        ]
        for t in range(40, 46):
            host.extend(_turn(t))
        host.append(
            {"role": "user", "content": dup, "api_content": BLOCK + "\n\n" + dup}
        )
        engine.ingest(deepcopy(host))
        trace = [_copies(engine)]
        for cycle in range(3):
            pre = deepcopy(host)
            out = engine.compress(deepcopy(host), force=True)
            engine.on_session_end("S0", pre)
            trace.append(_copies(engine))
            engine.on_session_start(
                "S0", boundary_reason="compression", old_session_id="S0", platform="acp"
            )
            host = [dict(r) for r in out] + [
                {"role": "assistant", "content": f"b{cycle}"}
            ]
            engine.ingest(deepcopy(host))
            host.extend(_turn(50 + cycle))
            engine.ingest(deepcopy(host))
            trace.append(_copies(engine))
        return trace


def cell_c4_late_stamp_off_current(tmp_path, _monkeypatch):
    plain = {"role": "user", "content": X, "message_uid": "h:" + "1" * 32}
    with _engine(tmp_path) as engine:
        engine.ingest([dict(plain, api_content=BLOCK)])
        trace = [_copies(engine)]
        _rebind(engine, "foreground", "new-conversation")
        engine.on_session_end(
            SESSION,
            [
                dict(plain, api_content=BLOCK, timestamp=1_700_000_009),
                {"role": "assistant", "content": "final"},
            ],
        )
        trace.append(_copies(engine))
        return trace


def cell_c4f_late_stamp_fast_end(tmp_path, monkeypatch):
    with _compression_engine(tmp_path, monkeypatch) as engine:
        host = _history(engine)
        u = dict(_turn(13)[0])
        u["api_content"] = BLOCK + "\n\n" + u["content"]
        host.append(u)
        engine.ingest(deepcopy(host))
        trace = [_copies(engine)]
        pre = deepcopy(host)
        engine.compress(deepcopy(host), force=True)
        pre[-1]["timestamp"] = (
            1_700_000_123  # the host stamps the carrier before the end
        )
        engine.on_session_end("S0", pre)
        trace.append(_copies(engine))
        trace.append(_fast_route(engine))
        return trace


def cell_c5_annotation_then_off_current(tmp_path, _monkeypatch):
    row = {"role": "user", "content": X, "timestamp": 1_700_000_001}
    with _engine(tmp_path) as engine:
        engine.ingest([dict(row, api_content=BLOCK)])
        trace = [_copies(engine)]
        annotated = dict(
            row, content=X + "\n\n" + _todo("Synthetic annotation"), api_content=BLOCK
        )
        engine.ingest([annotated])
        trace.append(_copies(engine))
        _rebind(engine, "foreground", "new-conversation")
        engine.on_session_end(
            SESSION, [annotated, {"role": "assistant", "content": "final"}]
        )
        trace.append(_copies(engine))
        return trace


# Distinct-delivery controls, including inherited fallback behavior.
def ctl_l0_two_rows_one_view(tmp_path, _monkeypatch):
    with _engine(tmp_path) as engine:
        row = {"role": "user", "content": X, "api_content": BLOCK}
        engine.ingest([row, _assistant("r"), dict(row)])
        return [_copies(engine)]


def ctl_l1_new_delivery_after_compression_rotation(tmp_path, monkeypatch):
    with _compression_engine(tmp_path, monkeypatch) as engine:
        host = _history(engine)
        u = dict(_turn(13)[0])
        u["api_content"] = BLOCK + "\n\n" + u["content"]
        host.append(u)
        engine.ingest(deepcopy(host))
        trace = [_copies(engine)]
        pre = deepcopy(host)
        out = engine.compress(deepcopy(host), force=True)
        engine.on_session_end("S0", pre)
        engine.on_session_start(
            "S1", boundary_reason="compression", old_session_id="S0", platform="acp"
        )
        host = [dict(r) for r in out] + [_turn(13)[1]]
        engine.ingest(deepcopy(host))
        trace.append(_copies(engine))
        host.append(dict(u))
        engine.ingest(deepcopy(host))
        trace.append(_copies(engine))  # a NEW delivery, same text
        return trace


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


def ctl_l3_new_delivery_first_seen_at_fast_end(tmp_path, monkeypatch):
    with _compression_engine(tmp_path, monkeypatch) as engine:
        go = "go"
        host = [
            {"role": "user", "content": go, "api_content": BLOCK + "\n\n" + go},
            {"role": "assistant", "content": "ok"},
        ]
        engine.ingest(deepcopy(host))
        for i in range(2, 14):
            host.extend(_turn(i))
            engine.ingest(deepcopy(host))
        trace = [_copies(engine)]
        pre = deepcopy(host)
        out = engine.compress(deepcopy(host), force=True)
        engine.on_session_end("S0", pre)
        engine.on_session_start(
            "S0", boundary_reason="compression", old_session_id="S0", platform="acp"
        )
        host = [dict(r) for r in out]
        trace.append(
            sum(r.get("content") == go for r in host)
        )  # 0: the first 'go' was compacted
        host += [{"role": "assistant", "content": "z"}, {"role": "user", "content": go}]
        engine.ingest(deepcopy(host))
        late = deepcopy(host)
        late[-1]["api_content"] = (
            BLOCK + "\n\n" + go
        )  # the second delivery, seen only at end
        engine.compress(deepcopy(host), force=True)  # compress never sees the block
        engine.on_session_end("S0", late)
        trace.append(_fast_route(engine))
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


def ctl_l5_idless_fallback_false_hit(tmp_path, _monkeypatch):
    """No alias step: A sits at ordinal 1 from the start. An unrelated prefix row is annotated so the off-current
    end derives no id. At the end A is stamped without api_content and a NEW B ("go") carries the same block. Want 2."""
    go = "go"
    with _engine(tmp_path) as engine:
        u0 = {"role": "user", "content": "hello"}
        uA = {"role": "user", "content": go, "api_content": BLOCK + "\n\n" + go}
        engine.ingest([u0, _assistant("a0"), uA, _assistant("a1")])
        trace = [_copies(engine)]
        u0x = dict(u0, content="hello\n\n" + _todo("Synthetic annotation"))
        uB = {"role": "user", "content": go}
        engine.ingest(
            [u0x, _assistant("a0"), uA, _assistant("a1"), uB, _assistant("a2")]
        )
        trace.append(_copies(engine))
        _rebind(engine, "foreground", "new-conversation")
        engine.on_session_end(
            SESSION,
            [
                u0x,
                _assistant("a0"),
                {"role": "user", "content": go, "timestamp": 1_700_000_050},
                _assistant("a1"),
                dict(uB, api_content=BLOCK + "\n\n" + go),
                _assistant("a2"),
                _assistant("final"),
            ],
        )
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
def cell_f3(tmp_path, monkeypatch, where):
    with _compression_engine(tmp_path, monkeypatch) as engine:
        go = "go"
        host = [
            {"role": "user", "content": go, "api_content": BLOCK + "\n\n" + go},
            _assistant("ok"),
        ]
        engine.ingest(deepcopy(host))
        for i in range(2, 14):
            host.extend(_turn(i))
            engine.ingest(deepcopy(host))
        trace = [_copies(engine)]
        pre = deepcopy(host)
        out = engine.compress(deepcopy(host), force=True)
        engine.on_session_end("S0", pre)
        engine.on_session_start(
            "S0", boundary_reason="compression", old_session_id="S0", platform="acp"
        )
        host = [dict(r) for r in out] + [
            _assistant("z"),
            {"role": "user", "content": go},
        ]
        engine.ingest(deepcopy(host))
        late = deepcopy(host)
        late[-1]["api_content"] = BLOCK + "\n\n" + go
        engine.compress(deepcopy(host), force=True)
        faults = []
        with monkeypatch.context() as patch:
            if where == "write":
                write_metadata = engine._store.write_metadata_json

                def fail_receipt_write(keys, *args, **kwargs):
                    if keys and keys[0].startswith("sidecar-message:v1:"):
                        faults.append("write")
                        raise _sqlite_busy()
                    return write_metadata(keys, *args, **kwargs)

                patch.setattr(engine._store, "write_metadata_json", fail_receipt_write)
            else:

                def fail_atomic_persist(*args, **kwargs):
                    faults.append("atomic")
                    raise _sqlite_busy()

                patch.setattr(
                    engine_module, "persist_sidecar_messages", fail_atomic_persist
                )
            engine.on_session_end("S0", late)
        # L3's fallback hit means the write fault is armed but never reached.
        assert faults == (["atomic"] if where == "atomic" else [])
        queued = sum(
            bool(tail.get("sidecars_only")) for tail in engine._pending_session_tails
        )
        trace += [_fast_route(engine), _copies(engine), f"tails={queued}"]
        engine.on_session_start(
            "S9", platform="acp", context_length=200_000
        )  # retry point
        trace += [_copies(engine), f"tails={len(engine._pending_session_tails)}"]
        return trace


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


def cell_f4a_rollback(tmp_path, monkeypatch, route):
    """Emulate v0.31.2 by disabling the P3 read and its write-through only.

    The rest of the sidecar reader is identical to v0.31.2 on this line.
    """
    with _compression_engine(tmp_path, monkeypatch) as engine:
        host, _, trace = _rotate_carrier_to_child(engine)
        assert trace == [1, 1, 1]
        monkeypatch.setattr(
            sidecar_ingest, "_read_lineage_carrier_receipt", lambda *args: None
        )
        if route == "foreground":
            host.extend(_turn(14))
            engine.ingest(deepcopy(host))
        else:  # an id-less sidecar call in the child (the off-current/fast call shape: no carrier ids)
            engine._persist_ingest_sidecars(
                "S1", engine._conversation_id, engine._session_platform, deepcopy(host)
            )
        trace.append(_copies(engine))
        return trace


def cell_f4a_l4(tmp_path, monkeypatch):
    """After the child's first sight, a NEW same-text delivery D at the same child ordinal, seen on an id-less call."""
    with _compression_engine(tmp_path, monkeypatch) as engine:
        _, u, trace = _rotate_carrier_to_child(engine)
        d = {"role": "user", "content": u["content"], "api_content": u["api_content"]}
        engine._persist_ingest_sidecars(
            "S1", engine._conversation_id, engine._session_platform, [d]
        )
        trace.append(_copies(engine))
        return trace


# F4b: legacy null receipts
def cell_f4b_carrier_replay(tmp_path, monkeypatch, session_id):
    """Replay a legacy null receipt with its original carrier."""
    with _compression_engine(tmp_path, monkeypatch) as engine:
        host = _history(engine)
        u = dict(_turn(13)[0])
        host.append(u)
        engine.ingest(deepcopy(host))
        pre = deepcopy(host)
        out = engine.compress(deepcopy(host), force=True)
        late = deepcopy(pre)
        late[-1]["api_content"] = BLOCK + "\n\n" + u["content"]
        engine.on_session_end("S0", late)
        trace = [_fast_route(engine), _copies(engine)]
        engine.on_session_start(
            session_id,
            boundary_reason="compression",
            old_session_id="S0",
            platform="acp",
        )
        host = [dict(r) for r in out] + [_turn(13)[1]]
        k = next(i for i, r in enumerate(host) if r.get("content") == u["content"])
        host[k] = dict(host[k], api_content=BLOCK + "\n\n" + u["content"])
        engine.ingest(deepcopy(host))
        trace.append(_copies(engine))
        return trace


def cell_f4b_inherit(tmp_path, monkeypatch):
    with _compression_engine(tmp_path, monkeypatch) as engine:
        go = "go"
        host = [{"role": "user", "content": go}, _assistant("ok")]
        engine.ingest(deepcopy(host))
        for i in range(2, 14):
            host.extend(_turn(i))
            engine.ingest(deepcopy(host))
        pre = deepcopy(host)
        out = engine.compress(deepcopy(host), force=True)
        late = deepcopy(pre)
        late[0]["api_content"] = BLOCK + "\n\n" + go
        engine.on_session_end("S0", late)
        trace = [_fast_route(engine), _copies(engine)]
        engine.on_session_start(
            "S0", boundary_reason="compression", old_session_id="S0", platform="acp"
        )
        host = [dict(r) for r in out]
        trace.append(sum(r.get("content") == go for r in host))
        host += [
            _assistant("z"),
            {"role": "user", "content": go, "api_content": BLOCK + "\n\n" + go},
        ]  # NEW delivery D
        engine.ingest(deepcopy(host))
        trace.append(_copies(engine))
        return trace


# three-session P3 control
def cell_three_session(tmp_path, monkeypatch):
    with _compression_engine(tmp_path, monkeypatch) as engine:
        host = _history(engine)
        u = dict(_turn(13)[0])
        host.append(u)
        engine.ingest(deepcopy(host))
        trace = [_copies(engine)]
        pre = deepcopy(host)
        out = engine.compress(deepcopy(host), force=True)
        engine.on_session_end("S0", pre)
        engine.on_session_start(
            "S1", boundary_reason="compression", old_session_id="S0", platform="acp"
        )
        host = [dict(r) for r in out] + [_turn(13)[1]]
        k = next(i for i, r in enumerate(host) if r.get("content") == u["content"])
        host[k] = dict(host[k], api_content=BLOCK + "\n\n" + u["content"])
        engine.ingest(deepcopy(host))
        trace.append(_copies(engine))  # S1 first recovers
        host.extend(_turn(14))
        engine.ingest(deepcopy(host))
        host.extend(_turn(15))
        engine.ingest(deepcopy(host))  # enough rows outside the fresh tail to compact
        pre = deepcopy(host)
        out = engine.compress(deepcopy(host), force=True)
        engine.on_session_end("S1", pre)
        trace += [_fast_route(engine), _copies(engine)]
        engine.on_session_start(
            "S2", boundary_reason="compression", old_session_id="S1", platform="acp"
        )
        host = [dict(r) for r in out] + [_assistant("after S1")]
        k = next(
            (i for i, r in enumerate(host) if r.get("content") == u["content"]), None
        )
        assert k is not None, "rotation did not carry the user row"
        host[k] = dict(host[k], api_content=BLOCK + "\n\n" + u["content"])
        engine.ingest(deepcopy(host))
        trace.append(_copies(engine))  # S2 replays
        trace.append(
            "preds=" + ",".join(engine._rotation_predecessor_session_ids("S2"))
        )
        return trace


@pytest.mark.parametrize(
    ("run_cell", "args", "after"),
    [
        pytest.param(cell_f1, (), [1, 2], id="F1"),
        pytest.param(cell_f1, (None,), [1, 2], id="F1-prime"),
        pytest.param(cell_f1_late_stamped_twin, (), [1, 2], id="F1-double-prime"),
        pytest.param(cell_f2_alias, (), [0, "fast", 2], id="F2a"),
        pytest.param(cell_f2_exchange, (1_700_000_001,), [1, "fast", 2], id="F2b"),
        pytest.param(cell_f2_exchange, (None,), [1, "fast", 2], id="F2c"),
        pytest.param(
            cell_f3, ("write",), [1, "fast", 1, "tails=0", 1, "tails=0"], id="F3w"
        ),
        pytest.param(
            cell_f3, ("atomic",), [1, "fast", 1, "tails=1", 1, "tails=0"], id="F3a"
        ),
        pytest.param(
            cell_f4a_rollback, ("foreground",), [1, 1, 1, 1], id="F4a-foreground"
        ),
        pytest.param(cell_f4a_rollback, ("idless",), [1, 1, 1, 2], id="F4a-idless"),
        pytest.param(cell_f4a_l4, (), [1, 1, 1, 2], id="F4a-L4"),
        pytest.param(
            cell_f4b_carrier_replay, ("S1",), ["fast", 1, 2], id="F4b-rotation"
        ),
        pytest.param(
            cell_f4b_carrier_replay, ("S0",), ["fast", 1, 1], id="F4b-own-carrier"
        ),
        pytest.param(cell_f4b_inherit, (), ["fast", 1, 0, 1], id="F4b-new-delivery"),
        pytest.param(
            cell_three_session, (), [0, 1, "fast", 1, 1, "preds=S1,S0"], id="3S"
        ),
        pytest.param(ctl_l5_idless_fallback_false_hit, (), [1, 1, 1], id="L5"),
        pytest.param(
            ctl_l4_refreshed_alias_vs_new_delivery, (), [1, 1, 1, 2, 0], id="L4"
        ),
        pytest.param(ctl_l3_sibling_first_carrier_in_view, (), [1, 2], id="L3s"),
        pytest.param(cell_c1_rebind, (True,), [1, 2, 3], id="C1-stamped"),
        pytest.param(cell_c1_rebind, (False,), [1, 2, 3], id="C1-unstamped"),
        pytest.param(cell_c2_compression_carried, (), [1, 1, 1, 1], id="C2"),
        pytest.param(cell_c3_ordinal_shift, (), [1, 1, 1, 1, 1, 2, 2], id="C3"),
        pytest.param(cell_c4_late_stamp_off_current, (), [1, 2], id="C4"),
        pytest.param(cell_c4f_late_stamp_fast_end, (), [1, 2, "fast"], id="C4f"),
        pytest.param(cell_c5_annotation_then_off_current, (), [1, 1, 2], id="C5"),
        pytest.param(ctl_l0_two_rows_one_view, (), [2], id="L0"),
        pytest.param(
            ctl_l1_new_delivery_after_compression_rotation, (), [1, 1, 2], id="L1"
        ),
        pytest.param(ctl_l2_new_session_new_delivery, (True,), [1, 2], id="L2-stamped"),
        pytest.param(
            ctl_l2_new_session_new_delivery, (False,), [1, 2], id="L2-unstamped"
        ),
        pytest.param(
            ctl_l3_new_delivery_first_seen_at_fast_end, (), [1, 0, "fast", 1], id="L3"
        ),
    ],
)
def test_sidecar_identity_after(tmp_path, monkeypatch, run_cell, args, after):
    assert run_cell(tmp_path, monkeypatch, *args) == after


@pytest.mark.parametrize(
    "stamp_b", [1_700_000_002, 1_700_000_001, None],
    ids=["distinct-stamps", "same-stamp", "unstamped"],
)
def test_unique_carrier_guard_swapped_twins(tmp_path, monkeypatch, stamp_b):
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
        pytest.param(None, [1, 1, 1, 1], id="unique-carrier"),
    ],
)
def test_unique_carrier_guard_scope(tmp_path, monkeypatch, twin_session, after):
    with _compression_engine(tmp_path, monkeypatch) as engine:
        host, _, trace = _rotate_carrier_to_child(engine, twin_session=twin_session)
        host.extend(_turn(14))
        engine.ingest(deepcopy(host))
        trace.append(_copies(engine))
        assert trace == after
