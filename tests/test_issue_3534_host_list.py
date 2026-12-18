"""#3534: an open store is on Hermes' list of open databases (``test_real_host_open_store_list.py`` has the real Hermes)."""
from __future__ import annotations

import sys
import threading
from types import ModuleType

import pytest

import hermes_lcm.db_bootstrap as bootstrap
from hermes_lcm.store import MessageStore


@pytest.fixture
def hermes(monkeypatch):
    """A Hermes process whose list is ``entries``."""
    package, module = ModuleType("hermes_cli"), ModuleType("hermes_cli.sqlite_safe_read")
    package.__path__ = []
    module.entries = []
    module.track_connection = lambda path: module.entries.append(str(path))
    monkeypatch.setitem(sys.modules, "hermes_cli", package)
    monkeypatch.setitem(sys.modules, "hermes_cli.sqlite_safe_read", module)
    monkeypatch.setattr(bootstrap, "_stores_on_host_list", set())
    return module


def _wait_for_entry():
    for thread in threading.enumerate():
        if thread.name == "lcm-host-list":
            thread.join(10)


def test_an_open_store_is_on_the_list_once(tmp_path, hermes):
    """Two chats share the process and the store, one of them through a link. Hermes compares resolved paths."""
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)
    first, second = MessageStore(real / "lcm.db"), MessageStore(tmp_path / "link" / "lcm.db")
    _wait_for_entry()
    try:
        assert hermes.entries == [str((real / "lcm.db").resolve())]
        first.close()
        _wait_for_entry()
        assert len(hermes.entries) == 1  # the other chat still holds the store
    finally:
        first.close()
        second.close()


def test_opening_a_store_does_not_wait_for_hermes(tmp_path, hermes):
    """Hermes holds the lock of its list while it reads a file, for as long as that takes."""
    entered, release = threading.Event(), threading.Event()

    def blocked(path):
        entered.set()
        release.wait(30)
        hermes.entries.append(path)

    hermes.track_connection = blocked
    store = MessageStore(tmp_path / "lcm.db")  # returns although the list is locked
    try:
        assert entered.wait(10)
        assert hermes.entries == []
        assert store.append("s", {"role": "user", "content": "hello"}) == 1
    finally:
        release.set()
        _wait_for_entry()
        store.close()
    assert len(hermes.entries) == 1


def _refuses(path):
    raise RuntimeError("no")


def _lacks_a_module(path):
    raise ModuleNotFoundError("No module named 'other'", name="other")


@pytest.mark.parametrize("state", ["no Hermes", "no list", "list refuses", "no thread"])
def test_without_the_list_the_store_opens_as_before(tmp_path, hermes, monkeypatch, state):
    if state == "no Hermes":  # both: with a real Hermes on the path, opening a store imports the package again
        monkeypatch.delitem(sys.modules, "hermes_cli")
        monkeypatch.delitem(sys.modules, "hermes_cli.sqlite_safe_read")
    elif state == "no list":
        monkeypatch.setitem(sys.modules, "hermes_cli.sqlite_safe_read", None)  # the import fails
    elif state == "list refuses":
        hermes.track_connection = _refuses
    else:
        def no_thread(self):
            raise RuntimeError("can't start new thread")
        monkeypatch.setattr(threading.Thread, "start", no_thread)
    store = MessageStore(tmp_path / "lcm.db")
    try:
        assert store.append("s", {"role": "user", "content": "hello"}) == 1
        _wait_for_entry()
        assert hermes.entries == []
    finally:
        store.close()


@pytest.mark.parametrize("state", ["list refuses", "list does not load", "list is incomplete", "no list module",
                                   "no thread"])
def test_after_a_failure_the_next_opening_tries_again(tmp_path, hermes, monkeypatch, state):
    MessageStore(tmp_path / "lcm.db").close()
    _wait_for_entry()
    hermes.entries.clear()
    bootstrap._stores_on_host_list.clear()
    with monkeypatch.context() as broken:
        if state == "list refuses":
            broken.setattr(hermes, "track_connection", _refuses)
        elif state == "list does not load":
            broken.setattr(hermes, "track_connection", _lacks_a_module)
        elif state == "list is incomplete":
            broken.delattr(hermes, "track_connection")
        elif state == "no list module":  # every supported Hermes has it (#3586), so a miss is a failure like any other
            broken.setitem(sys.modules, "hermes_cli.sqlite_safe_read", None)
        else:
            broken.setattr(threading.Thread, "start", _refuses)
        MessageStore(tmp_path / "lcm.db").close()
        _wait_for_entry()
    assert hermes.entries == []
    MessageStore(tmp_path / "lcm.db").close()
    _wait_for_entry()
    assert len(hermes.entries) == 1


def test_a_forked_process_makes_its_own_entry(tmp_path, hermes, monkeypatch):
    """It has the parent's set, but a thread that was still making the entry is gone."""
    MessageStore(tmp_path / "lcm.db").close()
    _wait_for_entry()
    hermes.entries.clear()
    child = bootstrap.os.getpid() + 1
    monkeypatch.setattr(bootstrap.os, "getpid", lambda: child)
    MessageStore(tmp_path / "lcm.db").close()
    _wait_for_entry()
    assert len(hermes.entries) == 1


def test_the_entry_is_there_before_the_opening_waits_for_another_writer(tmp_path, hermes, monkeypatch):
    MessageStore(tmp_path / "lcm.db").close()
    _wait_for_entry()
    hermes.entries.clear()
    bootstrap._stores_on_host_list.clear()
    seen, original = [], MessageStore._init_db

    def waits(self):
        _wait_for_entry()
        seen.append(list(hermes.entries))
        original(self)

    monkeypatch.setattr(MessageStore, "_init_db", waits)
    MessageStore(tmp_path / "lcm.db").close()
    assert len(seen[0]) == 1


def test_a_store_in_memory_is_not_on_the_list(hermes):
    store = MessageStore(":memory:")
    _wait_for_entry()
    store.close()
    assert hermes.entries == []
