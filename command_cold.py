"""Counts for a registered chat with no live engine (#2125)."""

from contextlib import closing
import json
import os
from pathlib import Path
import subprocess
import sys


def read_counts(path: Path, home: Path, profile: str, session_id: str | None):
    # SQLite reuses a process's writable WAL mapping even with readonly_shm.
    # A fresh reader can use the live WAL without updating a sibling's read marks.
    if Path(f"{path}-wal").exists():
        if os.name != "posix":  # readonly_shm belongs to SQLite's Unix VFS.
            raise OSError("read-only WAL index unavailable")
        result = subprocess.run(
            [sys.executable, "-I", "-B", __file__], timeout=5, check=True, env={},
            input=json.dumps([str(path), str(home), profile, session_id]), text=True, capture_output=True,
        )
        return json.loads(result.stdout)
    return _snapshot(path, home, profile, session_id)


def _snapshot(path, home, profile, session_id):
    from . import readonly_store
    from .store_owner import read_stamp

    # Ownership and counts share one snapshot. No engine bind or shutdown:
    # both can discard a live sibling's prepared summaries.
    with closing(readonly_store.open_readonly_connection(path, timeout=1, readonly_shm=True)) as conn:
        conn.execute("BEGIN")
        stamp = read_stamp(conn)
        own_path = path.is_relative_to(home) and not path.is_relative_to(home / "profiles")
        if stamp != profile and (stamp is not None or not own_path):
            return None
        version = readonly_store.check_schema(conn)
        if session_id is None:  # doctor counts the whole store
            messages = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
            nodes = conn.execute("SELECT COUNT(*) FROM summary_nodes").fetchone()[0]
        elif session_id:
            messages = conn.execute("SELECT COUNT(*) FROM messages WHERE session_id = ?", (session_id,)).fetchone()[0]
            nodes = conn.execute("SELECT COUNT(*) FROM summary_nodes WHERE session_id = ?", (session_id,)).fetchone()[0]
        else:
            messages = nodes = "unavailable without a session ID"
        return version, messages, nodes


if __name__ == "__main__":
    # Load this plugin's reader without registering the plugin or importing Hermes.
    import types

    __package__ = "hermes_lcm"
    package = sys.modules[__package__] = types.ModuleType(__package__)
    package.__path__ = [str(Path(__file__).resolve().parent)]
    database, directory, owner, sid = json.load(sys.stdin)
    print(json.dumps(_snapshot(Path(database), Path(directory), owner, sid)))
