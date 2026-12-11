import json
import os
import sqlite3
from contextlib import closing
from types import SimpleNamespace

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
        return result, [], run_cases.after_store(db)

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
