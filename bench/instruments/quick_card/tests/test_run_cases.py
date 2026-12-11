import json
import os
import sqlite3
import sys
from contextlib import closing
from importlib import import_module
from types import ModuleType, SimpleNamespace

import pytest

from bench.instruments.quick_card import overlay, run_cases, truth


@pytest.mark.parametrize("part", ["after-store rows", "engine scores"])
def test_main_checks_b3_before_stopping(monkeypatch, tmp_path, part):
    out, calls = tmp_path / "out", []
    for key in ("HOME", "HERMES_HOME", "TMPDIR", "LCM_HOST_MESSAGE_UID"):
        monkeypatch.setenv(key, str(tmp_path))
    monkeypatch.setattr(run_cases.run, "isolate", lambda *_: None)
    monkeypatch.setattr(run_cases.run.rt, "load", lambda *_: (None, None))
    monkeypatch.setattr(run_cases.subprocess, "check_output", lambda *_, **kw: "test")

    def drive(case, mode, root, modules, kit, observer):
        calls.append((case.name, root.name))
        root.mkdir(parents=True)
        db = root / "lcm.db"
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("CREATE TABLE messages (store_id, role, content, tool_call_id, observed_at)")
            conn.execute("INSERT INTO messages VALUES (1, 'user', 'same', NULL, ?)",
                         (1 + (observer is None and part == "after-store rows"),))
        writes = {0: 1} if observer is None and part == "engine scores" else {}
        result = {"engine": truth.score([None], writes, {}), "unreadable_payloads": 0}
        result["observer_errors"] = ["injected"] if observer and observer.fault else []
        return result, [], run_cases.after_store(db, root / "externalized")

    monkeypatch.setattr(run_cases, "drive", drive)
    assert run_cases.main(["--tree", str(tmp_path / "tree"), "--out", str(out), "--id-mode", "no-ids",
                           "--cases", "main-small,main-large"]) == 1
    assert os.environ["HOME"] == os.environ["HERMES_HOME"] == str(out / "home")
    assert calls == [("main-small", arm) for arm in ("on", "off", "failing")]
    row, = json.loads((out / "card.json").read_text())["rows"]
    assert row["B3"] is False and row["B3_failures"] == [part]


def test_default_overlay_omits_system_row_predicate():
    observer = overlay.Overlay()
    observer.classifier = SimpleNamespace(build_view=lambda *_, **kwargs: kwargs)
    assert "never_stored" not in observer.build_view(b"salt", [], None)


@pytest.fixture
def product_engine():
    # Load the product engine under its own package name, as the overlay tests load the codec, then remove the
    # modules this adds under that name or for the host's base class, so other tests keep their own imports.
    name = "_quick_card_predicate_tree"
    before = set(sys.modules)
    package = ModuleType(name)
    package.__path__ = [str(overlay.rt.REPO)]
    sys.modules[name] = package
    try:
        import_module("benchmarking.standalone").ensure_agent_context_engine_importable()
        engine_class = import_module(f"{name}.engine").LCMEngine
        # For system rows the rule reads no engine state (bound=False), so no __init__ is needed.
        yield engine_class.__new__(engine_class)
    finally:
        for module in set(sys.modules) - before:
            if module.split(".")[0] in (name, "agent"):
                del sys.modules[module]


def test_system_row_predicate_uses_the_engine_scaffold_rule(product_engine):
    prompt = "You are a helpful assistant."
    note = ("[Note: This conversation uses Lossless Context Management (LCM). "
            "Earlier turns have been compacted into hierarchical summaries below.]")
    notice = prompt + "\n\n[LCM survival fit: 3 earlier turns are summarized]"
    assert not overlay.never_stored_system(product_engine, {"role": "system", "content": prompt})
    assert overlay.never_stored_system(product_engine, {"role": "system", "content": note})
    assert overlay.never_stored_system(product_engine, {"role": "system", "content": notice})
    # The engine treats this user row as generated, so only the overlay's role check keeps it in the view.
    expanded = {"role": "user", "content": "[Expand for details: x]\n[Recent Summary (d0, node 1)] earlier turns"}
    assert product_engine._is_replayed_context_scaffold_message(expanded, bound=False)
    assert not overlay.never_stored_system(product_engine, expanded)


@pytest.mark.parametrize("second, equal", [(b"same", True), (b"different", False), (None, False)])
def test_after_store_compares_payload_bytes(tmp_path, second, equal):
    stores = []
    for arm, payload in (("on", b"same"), ("off", second)):
        folder = tmp_path / arm
        folder.mkdir()
        name = f"{arm}.json"
        if payload is not None:
            (folder / name).write_bytes(payload)
        db = folder / "store.db"
        content = f'[Externalized tool output: lcm_expand(externalized_ref="{name}"); ref={name}]'
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("CREATE TABLE messages (store_id, role, content, tool_call_id, observed_at)")
            conn.execute("INSERT INTO messages VALUES (1, 'tool', ?, 'call', 1)", (content,))
        stores.append(run_cases.after_store(db, folder))
    assert run_cases.same_store_rows(*stores) is equal
    if second is None:
        assert stores[1][0][0][2].count("UNRESOLVED:off.json") == 2
        assert not run_cases.same_store_rows(stores[1], stores[1])


@pytest.mark.parametrize("second, equal", [("b", True), ("c", False)])
def test_after_store_compares_lineage_groups(tmp_path, second, equal):
    bindings = []
    for arm, prefixes in (("on", ("a", "a")), ("off", ("b", second))):
        db = tmp_path / f"{arm}.db"
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("CREATE TABLE messages (store_id, role, content, tool_call_id, observed_at)")
            conn.execute("CREATE TABLE host_uid_bindings (store_id, uid, lineage_key, kind, binding_version, "
                         "proof_kind, first_check, disagree_seen)")
            conn.executemany("INSERT INTO host_uid_bindings VALUES (?, ?, ?, 'turn', 1, 'proof', 0, 0)",
                             [(i, f"uid-{i}", f"{p * 16}:session") for i, p in enumerate(prefixes)])
        bindings.append(run_cases.after_store(db, tmp_path)[1])
    assert (bindings[0] == bindings[1]) is equal


@pytest.mark.parametrize("content, equal", [("x", True), ("y", False)])
def test_after_store_ignores_payload_created_at(tmp_path, content, equal):
    stores = []
    for arm, payload in (("on", {"content": "x", "created_at": 1.0}), ("off", {"content": content, "created_at": 2.0})):
        folder = tmp_path / arm
        folder.mkdir()
        (folder / "p.json").write_text(json.dumps(payload))
        db = folder / "store.db"
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("CREATE TABLE messages (store_id, role, content, tool_call_id, observed_at)")
            conn.execute("INSERT INTO messages VALUES (1, 'tool', ?, 'call', 1)",
                         ('[Externalized tool output: lcm_expand(externalized_ref="p.json"); ref=p.json]',))
        stores.append(run_cases.after_store(db, folder))
    assert run_cases.same_store_rows(*stores) is equal
