"""``/lcm`` typed in a chat of a real Hermes gateway: who may type it, and what a group sees.

LCM-X is loaded by the real plugin manager at its shipped settings; the real dispatch and the real slash access
policy run. Only the chat platform is played.
"""

import contextlib
import json
import sqlite3
import subprocess
import textwrap

import pytest

from tests.test_real_host_bypass_cooldown_wire import HERMES
from tests.test_real_host_compress_first import make_home

pytestmark = pytest.mark.skipif(HERMES is None, reason="no real Hermes runtime available")

PROBE = textwrap.dedent(r"""
    import asyncio, json, os, socket, sys

    def blocked(*args, **kwargs):
        raise OSError("network blocked by probe")

    socket.socket.connect = socket.create_connection = socket.getaddrinfo = blocked
    from hermes_cli import plugins
    plugins.discover_plugins(force=True)
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.base import MessageEvent
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource

    admins = json.loads(sys.argv[1])

    class Runner(GatewayRunner):
        def __init__(self):  # the dispatch, the access policy and the session binding are Hermes' own
            self.config = GatewayConfig(platforms={
                p: PlatformConfig(enabled=True, extra={"group_allow_admin_from": admins}) for p in (Platform.TELEGRAM, Platform.SLACK)})
            self.adapters, self.session_store, self._draining = {}, None, False

        def _session_key_for_source(self, source):
            return f"agent:main:{source.platform.value}:{source.chat_type}:{source.chat_id}"

        def _resident_agent_for(self, key):
            return None

    async def main():
        runner, said = Runner(), {}
        for platform in (Platform.TELEGRAM, Platform.SLACK):
            for user in ("owner", "guest"):
                source = SessionSource(platform=platform, chat_id="-100777", chat_type="group", user_id=user)
                for text in ("/lcm", "/lcm map", "/lcm doctor", "/lcm help", "/lcm backup", "/lcm doctor repair apply"):
                    event = MessageEvent(text=text, source=source)
                    handled, reply, _ = await runner._hm_dispatch_plugin_command(event, source, "lcm")
                    said[f"{platform.value} {user} {text}"] = reply if handled else None
        return said

    said = asyncio.run(main())
    from hermes_cli.commands import _iter_plugin_command_entries
    menu = [list(entry) for entry in _iter_plugin_command_entries() if entry[0] == "lcm"]
    print(json.dumps({"said": said, "menu": menu, "backups": [
        name for _, _, names in os.walk(os.environ["HERMES_HOME"], followlinks=False) for name in names if "backup" in name]}))
""")


def play(tmp_path, admins, *, store_version=None, **extra):
    home = make_home(tmp_path)
    if store_version:
        with contextlib.closing(sqlite3.connect(home / "lcm.db")) as db, db:
            db.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)")
            db.execute("INSERT INTO metadata VALUES ('schema_version', ?)", (store_version,))
    python, src = HERMES
    env = {"HOME": str(tmp_path), "HERMES_HOME": str(home), "PATH": "/usr/bin:/bin", "TMPDIR": str(tmp_path),
           "HERMES_DISABLE_LAZY_INSTALLS": "1", "PYTHONDONTWRITEBYTECODE": "1", **extra}
    run = subprocess.run([python, "-c", PROBE, json.dumps(admins)], cwd=src or None, env=env, capture_output=True, text=True,
                         timeout=300, check=False)
    assert run.returncode == 0, run.stderr[-6000:]
    return json.loads(run.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("platform", ["telegram", "slack"])
def test_a_group_without_admins(tmp_path, platform):
    """Hermes lets everybody type every plugin command there, so LCM-X itself keeps the writing ones locked."""
    report = play(tmp_path, [])
    assert [entry[0] for entry in report["menu"]] == ["lcm"] and "doctor" in report["menu"][0][2], report["menu"]
    for user in ("owner", "guest"):
        said = {text: report["said"][f"{platform} {user} {text}"] for text in (
            "/lcm", "/lcm map", "/lcm doctor", "/lcm help", "/lcm backup", "/lcm doctor repair apply")}
        assert said["/lcm"].startswith("LCM status\n"), said
        assert said["/lcm doctor"].startswith("LCM doctor\nstatus: "), said
        assert said["/lcm map"].startswith(("Prompt", "LCM-X is not loaded for this chat yet")), said
        assert said["/lcm help"].startswith("LCM-X commands"), said
        for text in ("/lcm backup", "/lcm doctor repair apply"):
            assert said[text].startswith("This /lcm command is locked"), said
        assert not [text for text, answer in said.items() if str(tmp_path) in answer or "-100777" in answer], said
    assert report["backups"] == []


def test_a_store_newer_than_the_plugin_is_no_unknown_command(tmp_path):
    """After going back to an older LCM-X. Hermes answers "unknown command" when a handler raises (None here)."""
    said = play(tmp_path, [], store_version="99999")["said"]
    for text in ("/lcm", "/lcm doctor"):
        assert said[f"telegram guest {text}"].startswith("LCM-X could not answer here."), said
        assert "99999" not in said[f"telegram guest {text}"] and str(tmp_path) not in said[f"telegram guest {text}"], said


def test_a_group_with_admins_keeps_hermes_own_rule(tmp_path):
    report = play(tmp_path, ["owner"])["said"]
    assert report["telegram owner /lcm"].startswith("LCM status\n")
    assert not report["telegram guest /lcm"].startswith("LCM"), report["telegram guest /lcm"]


def test_one_unlocks_every_command_and_zero_takes_it_away(tmp_path):
    """The control: the same guest in the same group gets past the lock once the operator opened it."""
    (tmp_path / "on").mkdir(), (tmp_path / "off").mkdir()
    unlocked = play(tmp_path / "on", [], LCM_ENABLE_SLASH_COMMAND="1")["said"]
    assert str(tmp_path) in unlocked["telegram guest /lcm"]
    for text in ("/lcm help", "/lcm backup", "/lcm doctor repair apply"):  # LCM-X's own ownership rule may still refuse
        assert "locked" not in unlocked[f"telegram guest {text}"], unlocked
    assert set(play(tmp_path / "off", [], LCM_ENABLE_SLASH_COMMAND="0")["said"].values()) == {None}
