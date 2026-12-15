"""#1340: exercise profile naming and pre-registration refusal on the pinned Hermes hosts."""

import os
from pathlib import Path
import subprocess
import textwrap

import pytest

_REPO = Path(__file__).resolve().parents[1]
_PROBE = textwrap.dedent(
    """
    from contextlib import closing
    import importlib.util
    import os
    from pathlib import Path
    import sqlite3
    import sys
    import time

    from hermes_constants import profile_name_for_home
    from hermes_cli.profiles import current_profile_name
    try:
        from hermes_cli.sqlite_safe_read import has_live_connection
    except ImportError:
        has_live_connection = None

    repo, base = Path(sys.argv[1]), Path(os.environ["HERMES_HOME"])
    spec = importlib.util.spec_from_file_location(
        "hermes_lcm", repo / "__init__.py", submodule_search_locations=[str(repo)],
    )
    sys.modules["hermes_lcm"] = importlib.util.module_from_spec(spec)
    from hermes_lcm import store
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.engine import LCMEngine
    from hermes_lcm.store_owner import STAMP_KEY, StoreOwnerRefused, read_stamp

    work = base / "profiles" / "work"
    work.mkdir(parents=True)
    assert profile_name_for_home(str(base)) == "default"
    assert profile_name_for_home(str(work)) == "work"
    assert current_profile_name(default=None) == "default"

    target = work / "lcm.db"
    with closing(sqlite3.connect(target)) as conn, conn:
        conn.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO metadata VALUES(?, ?)", (STAMP_KEY, "work"))

    calls = []
    put = store.put_store_on_host_list
    def record(identity):
        calls.append(identity)
        return put(identity)
    store.put_store_on_host_list = record
    if has_live_connection is not None:
        assert not has_live_connection(target)

    # No captured home: the actual host's active default profile supplies N.
    visitor = LCMEngine(LCMConfig(database_path=str(target), embeddings_enabled=False), hermes_home="")
    try:
        try:
            visitor.on_session_start("visitor")
        except StoreOwnerRefused as exc:
            assert "opener profile: default" in str(exc) and "stamp profile: work" in str(exc)
        else:
            raise AssertionError("the default profile opened the work database")
        assert not calls
        if has_live_connection is not None:
            assert not has_live_connection(target)
    finally:
        visitor.shutdown()

    owner = LCMEngine(LCMConfig(embeddings_enabled=False), hermes_home=str(work))
    try:
        owner.on_session_start("owner")
        assert read_stamp(owner._store.connection) == "work"
        assert calls == [str(target.resolve())] * 2
        if has_live_connection is not None:
            deadline = time.monotonic() + 5
            while not has_live_connection(target) and time.monotonic() < deadline:
                time.sleep(0.01)
            assert has_live_connection(target)
    finally:
        owner.shutdown()
    """
)


def test_real_hermes_profile_names_and_refusal_before_host_list(tmp_path):
    python, source = os.environ.get("LCM_REAL_HERMES_PYTHON"), os.environ.get("LCM_REAL_HERMES_SRC")
    if not (python and source):
        pytest.skip("no pinned real Hermes runtime available")
    completed = subprocess.run(
        [python, "-B", "-c", _PROBE, str(_REPO)], cwd=source, capture_output=True, text=True, timeout=60, check=False,
        env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "HERMES_HOME": str(tmp_path / ".hermes"),
             "TMPDIR": str(tmp_path), "HERMES_DISABLE_LAZY_INSTALLS": "1"},
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
