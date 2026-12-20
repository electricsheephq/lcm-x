"""#3723: SQLite filename spellings and audit registry failure paths."""

from contextlib import closing
from pathlib import Path
import re
import sqlite3
import sys
import threading
from types import ModuleType, SimpleNamespace
import unicodedata
import weakref

import pytest

from tests.test_issue_3534_held_locks import _open, _replace_under, bootstrap
from tests.test_issue_3723_sqlite_audit_hook import REGISTRY, _copy, _locked


def test_hook_source_passes_dynamic_code_patterns():
    source = Path(bootstrap.__file__).read_text()
    patterns = (
        r"""\beval\s*\(\s*["']""",
        r"""\bexec\s*\(""",
        r"""compile\s*\(\s*[^\)]+,\s*["'].*["']\s*,\s*["']exec["']\s*\)""",
    )
    assert [match.group() for pattern in patterns for match in re.finditer(pattern, source)] == []


def _read_restored_store(store, path, spelling, *, uri=False):
    rows = _replace_under(store, str(path), "a backup")
    with closing(sqlite3.connect(spelling, uri=uri)) as conn:
        assert store._file_locks == {}, f"old locks kept for {spelling!r}"
        assert conn.execute("PRAGMA journal_mode=wal").fetchone() == ("wal",)
        assert conn.execute("SELECT count(*) FROM messages").fetchone() == (rows,)
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]


@pytest.mark.parametrize(("prefix", "suffix"), [
    ("", "/"), ("", "/."), ("", "//"), ("file:", "/"),
], ids=["slash", "dot", "double-slash", "uri-slash"])
def test_trailing_separators_release_old_locks(tmp_path, prefix, suffix):
    path = tmp_path / "lcm.db"
    with closing(_open(path)) as store:
        _read_restored_store(store, path, f"{prefix}{path}{suffix}", uri=bool(prefix))


def test_other_unicode_form_releases_old_locks(tmp_path):
    path = tmp_path / "lém.db"
    other_form = path.with_name(unicodedata.normalize("NFD", path.name))
    with closing(_open(path)) as store:
        if not other_form.exists():
            pytest.skip("needs a filesystem that equates NFC and NFD filenames")
        _read_restored_store(store, path, other_form)


def test_last_close_after_registry_swap_closes_connection(tmp_path, monkeypatch):
    with _copy() as (module, store_type), _locked(store_type, tmp_path / "lcm.db") as store:
        registry = sys.modules[REGISTRY]
        original = registry._lcm_x_store_checks
        conn = store._conn
        monkeypatch.setattr(registry, "_lcm_x_store_checks", [])
        store.close()
        assert all(ref() is not module._let_go_of_a_replaced_store for ref in original)
        assert store._conn is None
        with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
            conn.execute("SELECT 1")


def _dead_check():
    def check(event, args):
        pass

    return weakref.ref(check)


def test_dead_checks_are_pruned_on_add_and_remove(tmp_path, monkeypatch):
    registry = ModuleType(REGISTRY)
    registry.guard = threading.RLock()
    checks = [_dead_check()]
    monkeypatch.setitem(sys.modules, REGISTRY, registry)
    monkeypatch.setitem(vars(sqlite3), "_lcm_x_store_checks", checks)
    monkeypatch.setitem(vars(sqlite3), "_lcm_x_store_hook_refused", False)
    with _copy() as (module, store_type), _locked(store_type, tmp_path / "lcm.db"):
        assert [ref() for ref in checks] == [module._let_go_of_a_replaced_store]
        checks.append(_dead_check())
    assert checks == []


def test_failed_hook_creation_never_publishes_checks_or_takes_locks(tmp_path, monkeypatch):
    registry = ModuleType(REGISTRY)
    registry.guard = threading.RLock()
    monkeypatch.setitem(sys.modules, REGISTRY, registry)
    monkeypatch.delitem(vars(sqlite3), "_lcm_x_store_checks", raising=False)
    monkeypatch.delitem(vars(sqlite3), "_lcm_x_store_hook_refused", raising=False)

    def refuse(*args):
        raise RuntimeError("hook creation refused")

    with _copy() as (module, store_type):
        # Refuse the constructor used by each implementation under test.
        monkeypatch.setattr(module, "types", SimpleNamespace(FunctionType=refuse), raising=False)
        monkeypatch.setattr(module, "exec", refuse, raising=False)
        lock_counts = []
        published = []
        for name in ("first.db", "second.db"):
            with closing(store_type(tmp_path / name)) as store:
                store.hold_locks()
                lock_counts.append(len(store._file_locks))
                published.append(hasattr(registry, "_lcm_x_store_checks"))
        assert (lock_counts, published) == ([0, 0], [False, False])
        assert registry._lcm_x_store_hook_refused is True
