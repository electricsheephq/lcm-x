import sqlite3
import sys
import threading
from pathlib import Path

import pytest


def test_symlinked_in_repository_test_is_audited(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from tests.conftest import _message_store_callbacks
    from tests import message_store_callback_audit as audit

    linked_tests = tmp_path / 'linked-tests'
    linked_tests.symlink_to(Path(__file__).resolve().parent, target_is_directory=True)
    request = SimpleNamespace(node=SimpleNamespace(path=linked_tests / Path(__file__).name))
    installed = []
    monkeypatch.setenv('LCM_D1_AUDIT', 'scoped')
    monkeypatch.setattr(audit, 'install', lambda _patch: installed.append(True) or (lambda: None))
    fixture = _message_store_callbacks.__wrapped__(monkeypatch, request)
    next(fixture)
    try:
        assert installed == [True], 'symlinked in-repository test skipped D1 audit'
    finally:
        with pytest.raises(StopIteration):
            next(fixture)


@pytest.mark.parametrize('trace', [False, True])
@pytest.mark.parametrize('threaded', [False, True])
@pytest.mark.parametrize('profiled', [False, True])
@pytest.mark.parametrize('method', ['set_authorizer', 'set_trace_callback', 'set_progress_handler', 'create_function'])
def test_raw_store_callback_is_detected_without_path_resolution(
    tmp_path, monkeypatch, method, threaded, profiled, trace, fixed_sqlite,  # it swaps the connection's class (#1085)
):
    from hermes_lcm.db_bootstrap import StoreConnection
    from hermes_lcm.store import MessageStore
    from tests.message_store_callback_audit import CALLS, ROOT
    from tests.behaviour.ingest_trace_harness import TraceConnection
    import hermes_lcm.sqlite_session as session
    connect = sqlite3.connect
    if trace:
        monkeypatch.setattr(session.sqlite3, 'connect', lambda *a, **k: connect(*a, **dict(k, factory=TraceConnection)))
    store = MessageStore(tmp_path / 'audit-control.db')
    conn = store._conn
    assert type(conn) is (TraceConnection if trace else StoreConnection)
    args = {'set_authorizer': (lambda *_: 0,), 'set_trace_callback': (lambda *_: None,),
            'set_progress_handler': (lambda: 0, 1), 'create_function': ('probe', 0, lambda: 0)}
    code = compile('conn.' + method + '(*args)', str(ROOT / 'store.py'), 'exec')
    start = len(CALLS)
    previous = sys.getprofile()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(Path, 'resolve', lambda *_a, **_k: pytest.fail('audit resolved a path'))
            def register():
                if profiled:
                    sys.setprofile(lambda *_: None)
                exec(code, {'conn': conn, 'args': args[method]})
            if threaded:
                thread = threading.Thread(target=register)
                thread.start()
                thread.join(10)
                assert not thread.is_alive()
            else:
                register()
        assert CALLS[start:] == [(method, True, 'store.py', 1)]
    finally:
        sys.setprofile(previous)
        del CALLS[start:]
        store.close()


def test_audit_accepts_and_restores_an_active_cprofile(tmp_path):
    import subprocess
    code = """
import cProfile
import sys
from pathlib import Path
import pytest
import tests.conftest
from tests.message_store_callback_audit import install
from hermes_lcm.store import MessageStore
profiler = cProfile.Profile()
profiler.enable()
prior = sys.getprofile()
assert prior is None or (prior is profiler and not callable(profiler))
try:
    with pytest.MonkeyPatch.context() as patch:
        restore = install(patch)
        try:
            store = MessageStore(Path(sys.argv[1]))
            store.close()
        finally:
            restore()
        assert sys.getprofile() is prior
finally:
    profiler.disable()
"""
    result = subprocess.run([sys.executable, '-c', code, str(tmp_path / 'cprofile.db')],
                            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(not hasattr(threading, 'setprofile_all_threads'), reason='Python 3.12+ only')
def test_restore_clears_the_hook_it_set_on_every_thread(tmp_path):
    """A thread blocked in C keeps an all-threads hook, and on 3.12+ one such hook slows every thread."""
    import subprocess
    code = """
import sys
import threading
from pathlib import Path
import pytest
import tests.conftest
from tests.message_store_callback_audit import install
from hermes_lcm.store import MessageStore
real, calls = threading.setprofile_all_threads, []
def recorder(func):
    calls.append(func)
    real(func)
threading.setprofile_all_threads = recorder
with pytest.MonkeyPatch.context() as patch:
    restore = install(patch)
    try:
        MessageStore(Path(sys.argv[1])).close()
    finally:
        restore()
assert len(calls) == 2 and getattr(calls[0], '_d1_observer', False), calls
assert calls[-1] is None, calls
"""
    result = subprocess.run([sys.executable, '-c', code, str(tmp_path / 'all-threads.db')],
                            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_main_thread_callback_on_a_worker_opened_store_is_detected(tmp_path):
    from hermes_lcm.store import MessageStore
    from tests import message_store_callback_audit as audit
    start, gaps, stores = len(audit.CALLS), len(audit.GAPS), []
    thread = threading.Thread(target=lambda: stores.append(MessageStore(tmp_path / 'worker-open.db')))
    thread.start()
    thread.join(10)
    assert not thread.is_alive() and stores
    code = compile('conn.set_progress_handler(lambda: 0, 1)', str(audit.ROOT / 'store.py'), 'exec')
    try:
        exec(code, {'conn': stores[0]._conn})  # main thread: already running before the open
        if hasattr(threading, 'setprofile_all_threads'):
            assert audit.CALLS[start:] == [('set_progress_handler', True, 'store.py', 1)]
        else:  # Python 3.11: the gap is recorded, never a silent pass
            assert audit.CALLS[start:] == [] and 'MainThread' in audit.GAPS[gaps:]
    finally:
        del audit.CALLS[start:]
        stores[0].close()
