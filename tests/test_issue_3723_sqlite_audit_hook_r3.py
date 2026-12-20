"""#3723: a configured link must reach the replacement check before SQLite opens it."""

from contextlib import closing
import sqlite3
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from tests.test_issue_3534_held_locks import _replace_under
from tests.test_issue_3723_sqlite_audit_hook import REGISTRY, _copy, _locked


@pytest.mark.parametrize("opener", ["message-store", "writer"])
@pytest.mark.parametrize("first", ["real", "alias"])
def test_open_configured_name_after_restore(tmp_path, opener, first):
    real = tmp_path / "actual.db"
    alias = tmp_path / "alias.db"
    alias.symlink_to(real)
    older, newer = (real, alias) if first == "real" else (alias, real)

    with _copy() as (module, store_type), _locked(store_type, older) as old:
        rows = _replace_under(old, str(real), "a backup")
        assert real.with_name("actual.db-shm").is_file()
        opened = store_type(newer) if opener == "message-store" else module.writer_connection(str(newer))
        with closing(opened):
            assert old._file_locks == {}, "old locks survived the open under the second name"
            conn = opened.connection if opener == "message-store" else opened
            assert conn.execute("PRAGMA journal_mode=wal").fetchone()[0] == "wal"
            assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            assert [tuple(row) for row in conn.execute(
                "SELECT store_id, content FROM messages ORDER BY store_id"
            )] == [(n + 1, f"message {n} " * 300) for n in range(rows)]
        # The reverse order already passed via the held real name. Verify the
        # new registration contract in both orders as well as store integrity.
        assert {real.name, alias.name} <= getattr(module, "_configured_store_names", set())


def test_unrelated_open_does_no_work_with_a_configured_alias(tmp_path, monkeypatch):
    actual = tmp_path / "actual.db"
    alias = tmp_path / "configured.db"
    alias.symlink_to(actual)
    other = tmp_path / "unregistered.db"
    other.symlink_to(actual)

    with _copy() as (module, store_type), _locked(store_type, actual):
        with closing(store_type(alias)):
            pass
        stat, realpath = Mock(wraps=module.os.stat), Mock(wraps=module.os.path.realpath)
        with monkeypatch.context() as patch:
            patch.setattr(module, "os", SimpleNamespace(
                fsdecode=module.os.fsdecode, stat=stat,
                path=SimpleNamespace(realpath=realpath, basename=module.os.path.basename,
                                     normpath=module.os.path.normpath),
            ))
            guard, lock_handles, logger = MagicMock(), Mock(), Mock()
            patch.setattr(module, "_store_locks_guard", guard)
            patch.setattr(module, "_lock_handles", lock_handles)
            patch.setattr(module, "logger", logger)
            with closing(sqlite3.connect(other.as_uri(), uri=True)):
                pass
            assert [mock.call_count for mock in (stat, realpath, guard.__enter__, lock_handles)] == [0, 0, 0, 0]
            assert logger.mock_calls == []

            # The configured alias reaches the file check even though no held
            # lock record contains its name.
            sys.audit("sqlite3.connect", str(alias))
            realpath.assert_called_once_with(str(alias))


def test_registered_names_do_not_keep_an_idle_check(tmp_path, monkeypatch):
    actual = tmp_path / "actual.db"
    alias = tmp_path / "configured.db"
    alias.symlink_to(actual)
    with _copy() as (module, store_type):
        check = Mock(wraps=module._let_go_of_a_replaced_store)
        monkeypatch.setattr(module, "_let_go_of_a_replaced_store", check)
        with _locked(store_type, actual):
            with closing(module.writer_connection(str(alias))):
                pass
            assert check in [ref() for ref in sys.modules[REGISTRY]._lcm_x_store_checks]
        check.reset_mock()
        with closing(sqlite3.connect(alias)):
            pass
        check.assert_not_called()
        assert check not in [ref() for ref in sys.modules[REGISTRY]._lcm_x_store_checks]
        assert alias.name in getattr(module, "_configured_store_names", set())
