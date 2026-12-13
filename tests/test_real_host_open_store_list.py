"""#3534: a real Hermes leaves the files of an open LCM-X store alone, and the store keeps its locks."""

import subprocess
import textwrap
from pathlib import Path

import pytest

from tests.test_real_host_bypass_cooldown_wire import _hermes_python

_REPO = Path(__file__).resolve().parents[1]
_PROBE = textwrap.dedent(
    """
    import importlib.util
    import os
    import subprocess
    import sys
    import time
    from pathlib import Path

    from agent import context_references as references
    try:
        from hermes_cli.sqlite_safe_read import LiveConnectionError, has_live_connection, offline_file_access
        references.offline_file_access
    except (ImportError, AttributeError):
        print("NO LIST")
        raise SystemExit(0)

    root, home = Path(os.environ["PROBE_REPO"]), Path(os.environ["HERMES_HOME"])
    spec = importlib.util.spec_from_file_location(
        "hermes_lcm", root / "__init__.py", submodule_search_locations=[str(root)]
    )
    sys.modules["hermes_lcm"] = importlib.util.module_from_spec(spec)
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.engine import LCMEngine

    store, opened = home / "lcm.db", []

    def record(event, args):
        if event == "open" and "lcm.db" in str(args[0]):
            opened.append(os.path.basename(str(args[0])))

    engine = LCMEngine(config=LCMConfig(database_path=str(store)), hermes_home=str(home))
    try:
        writer = engine._store._conn  # the store opens here, and a thread enters it in the list
        deadline = time.monotonic() + 5
        while not has_live_connection(store) and time.monotonic() < deadline:
            time.sleep(0.01)
        writer.execute("BEGIN IMMEDIATE")  # this process is in the middle of a write
        sys.addaudithook(record)
        for text in (f"look at @folder:{home}", f"look at @file:{store}"):
            references.preprocess_context_references(text, cwd=home, context_length=200_000, allowed_root=home)
        other = subprocess.run(
            [sys.executable, "-I", "-c",
             "import sqlite3, sys; sqlite3.connect(sys.argv[1], timeout=0, isolation_level=None).execute('BEGIN IMMEDIATE')",
             str(store)], capture_output=True, text=True)
        assert opened == [], f"Hermes opened {sorted(set(opened))}; a second writer " + (
            "is refused" if other.returncode else "gets in")
        assert other.returncode and "locked" in other.stderr, "a second writer gets in"
        for name in ("lcm.db", "lcm.db-wal", "lcm.db-shm"):  # what the file browser asks before it reads or renames
            try:
                with offline_file_access(home / name):
                    raise AssertionError(f"Hermes would open {name}")
            except LiveConnectionError:
                pass
        writer.execute("ROLLBACK")
    finally:
        engine.shutdown()
    """
)


def test_real_hermes_leaves_an_open_store_alone(tmp_path):
    host = _hermes_python()
    if host is None:
        pytest.skip("no real Hermes runtime available")
    python, source = host
    home = tmp_path / "hermes-home"
    home.mkdir()
    completed = subprocess.run(
        [python, "-B", "-c", _PROBE], cwd=source or None, capture_output=True, text=True, timeout=60, check=False,
        env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "HERMES_HOME": str(home),
             "PROBE_REPO": str(_REPO), "TMPDIR": str(tmp_path), "HERMES_DISABLE_LAZY_INSTALLS": "1"},
    )
    if completed.stdout.startswith("NO LIST"):
        pytest.skip("this Hermes has no list of open databases")
    assert completed.returncode == 0, completed.stdout + completed.stderr
