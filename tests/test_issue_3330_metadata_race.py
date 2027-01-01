"""A delayed FTS scan must leave a replacement database to its initializer."""

import sqlite3
import threading
from contextlib import ExitStack, closing

import pytest

from hermes_lcm import db_bootstrap
from hermes_lcm.store import build_message_fts_spec
from tests.test_issue_2521_spillover_upgrade_replay import FIXTURE, _v0292_store


@pytest.mark.parametrize("restore_open", [False, True], ids=["missing-file", "fresh-connection"])
def test_stale_fts_scan_cannot_create_metadata_before_fixture_restore(tmp_path, monkeypatch, restore_open):
    rows, _, _ = _v0292_store(tmp_path)
    home = tmp_path / "hermes"
    path = home / "lcm.db"
    dump = FIXTURE.read_text(encoding="utf-8").replace("@HERMES_HOME@", str(home))
    scan_waiting, release_scan, scan_finished = (threading.Event() for _ in range(3))
    run_scan = db_bootstrap._run_background_integrity_scan

    def held_scan(*args):
        scan_waiting.set()
        if release_scan.wait(10):
            run_scan(*args)
            scan_finished.set()

    monkeypatch.setattr(db_bootstrap, "INTEGRITY_SCAN_QUIET_SECONDS", 0)
    monkeypatch.setattr(db_bootstrap, "_run_background_integrity_scan", held_scan)
    try:
        with closing(sqlite3.connect(path)) as original:
            assert db_bootstrap._dispatch_background_integrity_scan(original, build_message_fts_spec())
        assert scan_waiting.wait(5), "the old database's integrity worker did not start"
        home.rename(tmp_path / "previous-hermes")
        home.mkdir()
        with ExitStack() as stack:
            # The old scan can arrive before the next cell's open or before its first DDL.
            restore = stack.enter_context(closing(sqlite3.connect(path))) if restore_open else None
            release_scan.set()
            assert scan_finished.wait(5), "the old database's integrity worker did not finish"
            if restore is None:
                restore = stack.enter_context(closing(sqlite3.connect(path)))
            restore.executescript(dump)
            assert restore.execute("SELECT COUNT(*) FROM messages").fetchone() == (len(rows),)
            assert restore.execute(
                "SELECT value FROM metadata WHERE key = 'schema_version'"
            ).fetchone() == ("5",)
    finally:
        release_scan.set()
        db_bootstrap.join_background_integrity_scans(5)
