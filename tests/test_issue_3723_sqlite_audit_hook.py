"""#3723: a process-wide hook tracks only stores with LCM-X locks."""
from contextlib import closing, contextmanager
import importlib
import os
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from tests.recorder_replay import load_plugin, unload_plugin
from tests.test_issue_3534_held_locks import _ended, _in_fork, _open, _replace_under, bootstrap


REGISTRY = "_lcm_x_sqlite_audit"


@contextmanager
def _copy():
    plugin = load_plugin(Path(bootstrap.__file__).parent, prefix="lcm_audit_scope")
    try:
        yield (importlib.import_module(plugin.__name__ + ".db_bootstrap"),
               importlib.import_module(plugin.__name__ + ".store").MessageStore)
    finally:
        unload_plugin(plugin)


@contextmanager
def _locked(store_type, path):
    with closing(store_type(path)) as store:
        store.hold_locks()
        assert len(store._file_locks) == 2
        yield store


def _checks():
    registry = sys.modules.get(REGISTRY, sqlite3)
    return [ref() for ref in registry._lcm_x_store_checks]


def _replace_and_open(store, path, spelling=None):
    rows = _replace_under(store, str(path), "a backup")
    with closing(sqlite3.connect(path if spelling is None else spelling)) as conn:
        assert conn.execute("SELECT count(*) FROM messages").fetchone() == (rows,)
    assert store._file_locks == {}


@pytest.mark.parametrize("kind", ["file", "memory", "uri"])
def test_other_names_do_no_work(tmp_path, monkeypatch, kind):
    other = tmp_path / "other.db"
    database = {"file": other, "memory": ":memory:", "uri": other.as_uri()}[kind]
    with closing(_open(tmp_path / "lcm.db")):
        stat, realpath = Mock(wraps=bootstrap.os.stat), Mock(wraps=bootstrap.os.path.realpath)
        guard, logger = MagicMock(), Mock()
        guard.__enter__.side_effect = bootstrap._store_locks_guard.__enter__
        guard.__exit__.side_effect = bootstrap._store_locks_guard.__exit__
        lock_handles = Mock(wraps=bootstrap._lock_handles)
        with monkeypatch.context() as patch:
            patch.setattr(bootstrap, "os", SimpleNamespace(
                fsdecode=bootstrap.os.fsdecode, stat=stat,
                path=SimpleNamespace(realpath=realpath, basename=bootstrap.os.path.basename,
                                     normpath=bootstrap.os.path.normpath),
            ))
            patch.setattr(bootstrap, "_store_locks_guard", guard)
            patch.setattr(bootstrap, "_lock_handles", lock_handles)
            patch.setattr(bootstrap, "logger", logger)
            sqlite3.connect(database, uri=kind == "uri").close()
        assert [mock.call_count for mock in (stat, realpath, guard.__enter__, lock_handles)] == [0, 0, 0, 0]
        assert logger.mock_calls == []


def test_same_name_in_another_folder_keeps_the_held_locks(tmp_path):
    other = tmp_path / "another"
    other.mkdir()
    with closing(_open(tmp_path / "lcm.db")) as store:
        before = store._file_locks.copy()
        with closing(sqlite3.connect(other / "lcm.db")) as conn:
            assert conn.execute("SELECT 1").fetchone() == (1,)
        assert store._file_locks == before
        # The same-name check is active in the private registry.
        assert bootstrap._let_go_of_a_replaced_store in [
            ref() for ref in sys.modules[REGISTRY]._lcm_x_store_checks
        ]


def test_sqlite_module_holds_no_state(tmp_path):
    with closing(_open(tmp_path / "lcm.db")):
        assert not [name for name in vars(sqlite3) if name.startswith("_lcm_x")]
    assert not [name for name in vars(sqlite3) if name.startswith("_lcm_x")]


def test_last_close_removes_check_and_reopen_restores_it(tmp_path, monkeypatch):
    path = tmp_path / "lcm.db"
    with _copy() as (module, store_type):
        check = Mock(wraps=module._let_go_of_a_replaced_store)
        monkeypatch.setattr(module, "_let_go_of_a_replaced_store", check)
        with _locked(store_type, path):
            assert check in _checks()
            check.reset_mock()
            sys.audit("lcm.test_unrelated_audit_event")
            check.assert_not_called()
        check.reset_mock()
        sqlite3.connect(path).close()
        check.assert_not_called()
        assert check not in _checks()
        assert module._watching_for_replaced_stores is False
        with _locked(store_type, path) as store:
            assert check in _checks()
            _replace_and_open(store, path)
            assert check not in _checks()


def test_copies_share_one_hook_through_close_and_reload(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, REGISTRY, None)
    del sys.modules[REGISTRY]
    monkeypatch.delitem(vars(sqlite3), "_lcm_x_store_checks", raising=False)
    add = Mock(wraps=sys.addaudithook)
    monkeypatch.setattr(sys, "addaudithook", add)
    with _copy() as (first, first_store):
        with _locked(first_store, tmp_path / "first.db"):
            with _copy() as (second, second_store):
                with _locked(second_store, tmp_path / "second.db"):
                    assert set(_checks()) == {first._let_go_of_a_replaced_store, second._let_go_of_a_replaced_store}
            assert _checks() == [first._let_go_of_a_replaced_store]
        assert _checks() == []
    path = tmp_path / "lcm.db"
    with _copy() as (_, newest_store), _locked(newest_store, path) as store:
        _replace_and_open(store, path)
    assert _checks() == []
    assert add.call_count == 1


@pytest.mark.parametrize("refused", [False, True])
def test_adopts_old_checks_and_refusal_without_adding_a_hook(tmp_path, monkeypatch, refused):
    monkeypatch.setitem(sys.modules, REGISTRY, None)
    del sys.modules[REGISTRY]
    checks = []

    def legacy_hook(event, args):
        if event == "sqlite3.connect":
            for ref in list(checks):
                check = ref()
                if check is not None:
                    check(event, args)

    if not refused:
        sys.addaudithook(legacy_hook)
    monkeypatch.setitem(vars(sqlite3), "_lcm_x_store_checks", checks)
    monkeypatch.setitem(vars(sqlite3), "_lcm_x_store_hook_refused", refused)
    add = Mock(side_effect=AssertionError("a second audit hook"))
    monkeypatch.setattr(sys, "addaudithook", add)
    path = tmp_path / "lcm.db"
    with _copy() as (_, store_type), closing(store_type(path)) as store:
        store.hold_locks()
        assert not [name for name in vars(sqlite3) if name.startswith("_lcm_x")]
        assert sys.modules[REGISTRY]._lcm_x_store_checks is checks
        assert sys.modules[REGISTRY]._lcm_x_store_hook_refused is refused
        if refused:
            assert store._file_locks == {}
        else:
            assert len(store._file_locks) == 2
            _replace_and_open(store, path)
    assert checks == []
    add.assert_not_called()


def test_one_of_two_stores_keeps_the_check(tmp_path):
    path = tmp_path / "lcm.db"
    with _copy() as (module, store_type), _locked(store_type, path) as store:
        with _locked(store_type, tmp_path / "second.db"):
            assert _checks().count(module._let_go_of_a_replaced_store) == 1
        assert module._let_go_of_a_replaced_store in _checks()
        _replace_and_open(store, path)
        assert module._let_go_of_a_replaced_store not in _checks()


def test_hook_is_lazy_and_uses_only_private_module_globals(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, REGISTRY, None)
    del sys.modules[REGISTRY]
    monkeypatch.delitem(vars(sqlite3), "_lcm_x_store_checks", raising=False)
    add = Mock(wraps=sys.addaudithook)
    monkeypatch.setattr(sys, "addaudithook", add)
    with _copy() as (module, store_type), closing(store_type(tmp_path / "lcm.db")) as store:
        add.assert_not_called()
        assert REGISTRY not in sys.modules
        store.hold_locks()
        add.assert_called_once()
        hook = add.call_args.args[0]
        assert hook.__globals__ is not vars(module)
        assert hook.__globals__ is vars(sys.modules[REGISTRY])
        assert hook.__closure__ is None


def test_different_case_still_releases_replaced_store(tmp_path):
    path = tmp_path / "lcm.db"
    upper = path.with_name("LCM.DB")
    path.touch()
    if not upper.exists():
        pytest.skip("needs a case-insensitive filesystem")
    path.unlink()
    with _copy() as (module, store_type), _locked(store_type, path) as store:
        _replace_and_open(store, path, upper)
        assert module._let_go_of_a_replaced_store not in _checks()


@pytest.mark.parametrize("spelling", ["by link", "by resolved path"])
def test_both_names_of_a_locked_link_are_checked(tmp_path, spelling):
    path = tmp_path / "actual.db"
    alias = tmp_path / "lcm.db"
    alias.symlink_to(path)
    with _copy() as (module, store_type), _locked(store_type, alias) as store:
        _replace_and_open(store, path, alias if spelling == "by link" else path)
        assert module._let_go_of_a_replaced_store not in _checks()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.filterwarnings("ignore:.*multi-threaded.*:DeprecationWarning")
def test_fork_forgets_the_check_but_leaves_the_parents_check(tmp_path):
    with _copy() as (module, store_type), _locked(store_type, tmp_path / "lcm.db"):
        check = module._let_go_of_a_replaced_store

        def child():
            assert check not in _checks()
            assert module._watching_for_replaced_stores is False

        assert _ended(_in_fork(child)) == 0
        assert check in _checks()
