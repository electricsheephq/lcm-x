"""Exercise the Claude summary route with a local stand-in for the CLI."""

import hashlib
import json
import os
from pathlib import Path
import plistlib
import re
import secrets
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

import pytest
from test_eval2_harness import TRACK

import run_views as views
from s2.s2lib import seam


class FakeSignIn(SimpleNamespace):
    def __repr__(self):
        # Pytest includes fixture representations in assertion tracebacks.
        return "<mocked sign-in>"


@pytest.fixture
def fake_signin(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(seam.HARNESS))
    from lanes import claude

    passwd_home = tmp_path / "passwd-home"
    token = "fake-signin-" + secrets.token_hex(16)
    signin = FakeSignIn(
        token=token, lookups=[], uids=[], home=passwd_home,
        preferences=passwd_home / "Library/Preferences/com.apple.security.plist",
        argv=["security", "find-generic-password", "-s", "Claude Code-credentials",
              "-a", "fixture-account", "-w"],
        stdout=json.dumps({"claudeAiOauth": {"accessToken": token}}), stderr="", returncode=0, error=None,
    )
    real_run = subprocess.run

    def stub_security(argv, **kwargs):
        if Path(argv[0]).name != "security":
            return real_run(argv, **kwargs)
        signin.lookups.append(argv)
        if argv != signin.argv:
            pytest.fail("unexpected arguments to the mocked keychain lookup", pytrace=False)
        if signin.error is not None:
            raise signin.error
        return subprocess.CompletedProcess(argv, signin.returncode, signin.stdout, signin.stderr)

    def passwd_entry(uid):
        signin.uids.append(uid)
        return SimpleNamespace(pw_dir=str(passwd_home))

    assert str(passwd_home) != os.environ["HOME"]
    monkeypatch.setattr(claude.getpass, "getuser", lambda: "fixture-account")
    monkeypatch.setattr(claude.pwd, "getpwuid", passwd_entry)
    monkeypatch.setattr(claude.subprocess, "run", stub_security)
    return signin


@pytest.fixture
def managed_config_paths(tmp_path, monkeypatch, fake_signin):
    from lanes import claude

    paths = (
        tmp_path / "Library/Application Support/ClaudeCode",
        tmp_path / "Library/Managed Preferences/com.anthropic.claudecode.plist",
        tmp_path / "Library/Managed Preferences/fixture-account/com.anthropic.claudecode.plist",
        tmp_path / "etc/claude-code",
    )
    monkeypatch.setattr(claude, "MANAGED_CONFIG_PATHS", paths)
    return paths


@pytest.fixture
def fake_claude(tmp_path, monkeypatch, managed_config_paths, fake_signin):
    base = tmp_path / "call-base"
    base.mkdir()
    out = tmp_path / "run"
    record = tmp_path / "cli.jsonl"
    binary = tmp_path / "claude-fixture"
    binary.write_text(f"#!{sys.executable}\n" + r"""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

args = sys.argv[1:]
cwd = Path.cwd()
signin_digest = hashlib.sha256(os.environ["CLAUDE_CODE_OAUTH_TOKEN"].encode()).hexdigest()
with Path(os.environ["ROUTE_TEST_RECORD"]).open("a") as out:
    out.write(json.dumps(dict(argv=args, cwd=str(cwd), entries=sorted(p.name for p in cwd.iterdir()),
                              stdin=sys.stdin.read(), env_keys=sorted(os.environ),
                              env={key: os.environ[key] for key in
                                   ("HOME", "HERMES_HOME")},
                              signin_matches=signin_digest == os.environ["ROUTE_TEST_SIGNIN_SHA256"],
                              kept=os.environ.get("ROUTE_TEST_KEPT"))) + "\n")
mode = os.environ.get("ROUTE_TEST_MODE")
if mode == "timeout":
    time.sleep(30)
if mode == "non-json":
    print("fixture emitted non-JSON")
    sys.exit(0)
if mode == "exit":
    print(json.dumps(dict(result="fixture exited non-zero")))
    sys.exit(1)
reply = os.environ["ROUTE_TEST_REPLY"].replace("{{fixture-cwd}}", str(cwd))
if "--system-prompt" in args:
    system = args[args.index("--system-prompt") + 1]
    opener = re.search(r'<lcm-summary nonce="[a-f0-9]+">', system)
    if opener:
        reply = reply.replace("{{fixture-opener}}", opener[0])
        closer = os.environ.get("ROUTE_TEST_CLOSER", "</lcm-summary>")
        separator = os.environ.get("ROUTE_TEST_TAG_SEPARATOR", "\n")
        reply = f"{opener[0]}{separator}{reply}{separator}{closer}"
print(json.dumps(dict(result=reply)))
""")
    binary.chmod(0o700)
    for key, value in dict(CLAUDE_BIN=binary, CLAUDE_CONFIG_DIR="inherited-config",
                           CLAUDE_CODE_OAUTH_TOKEN="inherited-token", CLAUDE_TEST="inherited",
                           ANTHROPIC_TEST="inherited", TRACK_S_CLAUDE_CWD_BASE=base,
                           TRACK_S_OUT=out, ROUTE_TEST_RECORD=record, ROUTE_TEST_KEPT="kept",
                           ROUTE_TEST_REPLY="The fixture replay preserves the pending request.").items():
        monkeypatch.setenv(key, str(value))

    monkeypatch.setenv("ROUTE_TEST_SIGNIN_SHA256", hashlib.sha256(fake_signin.token.encode()).hexdigest())

    # Keep pytest scratch on this machine while modeling a base outside the host's .claude ancestry.
    # Instruction markers placed inside the fixture are still checked against the real filesystem.
    is_dir = Path.is_dir

    def fixture_is_dir(path):
        if path.name == ".claude" and path.parent in tmp_path.parents:
            return False
        return is_dir(path)

    monkeypatch.setattr(Path, "is_dir", fixture_is_dir)
    return base, record


def summary_call(system, user_parts):
    calls = seam.call_llm(task="compression", messages=[
        {"role": "system", "content": system},
        *({"role": "user", "content": part} for part in user_parts),
    ])
    meta = seam.take()[0][-1]
    return calls.choices[0].message.content, meta


def assert_signin_lookups(signin, count):
    assert signin.lookups == [signin.argv] * count
    assert signin.uids == [os.getuid()] * count


def assert_no_signin(signin, printed, roots, **records):
    token = signin.token.encode()
    records.update(stdout=printed.out, stderr=printed.err)
    for name, value in records.items():
        if token in value.encode():
            pytest.fail(f"fake sign-in value found in {name}", pytrace=False)
    for root in roots:
        for path in root.rglob("*"):
            if path.is_file() and token in path.read_bytes():
                pytest.fail(f"fake sign-in value found in {path}", pytrace=False)


def assert_cli_signin(call, signin):
    if not call["signin_matches"]:
        pytest.fail("fake CLI did not receive the sign-in value via its environment", pytrace=False)
    token = signin.token
    if any(token in arg for arg in call["argv"]) or token in call["stdin"]:
        pytest.fail("fake sign-in value found in CLI argv or stdin", pytrace=False)


@pytest.mark.parametrize("with_second_keychain", [False, True])
def test_claude_uses_passwd_keychain_search_list(
    fake_claude, fake_signin, tmp_path, capsys, caplog, with_second_keychain,
):
    base, record = fake_claude
    keychains = fake_signin.home / "Library/Keychains"
    keychains.mkdir(parents=True)
    first = keychains / "first.keychain-db"
    first.touch()
    names = ["~/Library/Keychains/first.keychain", "~/Library/Keychains/missing.keychain"]
    expected = [str(first)]
    if with_second_keychain:
        second = keychains / "second.keychain"
        second.touch()
        second.with_name(second.name + "-db").touch()
        names.append(str(second))
        expected.append(str(second))
    names.append(str(first))
    fake_signin.preferences.parent.mkdir(parents=True)
    fake_signin.preferences.write_bytes(plistlib.dumps({"DLDBSearchList": [{"DbName": name} for name in names]}))
    fake_signin.argv.extend(expected)

    seam.set_lane("claude:fixture-model", base)
    _, meta = summary_call("Summarize.", ["The request is pending."])

    assert_signin_lookups(fake_signin, 1)
    assert_cli_signin(json.loads(record.read_text()), fake_signin)
    assert type(meta["keychain_search_list_length"]) is int
    assert meta["keychain_search_list_length"] == len(expected)
    metadata = json.dumps(meta)
    assert all(path not in metadata for path in expected)
    assert_no_signin(fake_signin, capsys.readouterr(), [tmp_path], metadata=metadata, logs=caplog.text)


@pytest.mark.parametrize("plist_bytes", [
    pytest.param(None, id="missing"),
    pytest.param(b"not a plist", id="invalid-header"),
    pytest.param(b"<?xml version='1.0'?><plist><dict>", id="truncated-xml"),
    pytest.param(plistlib.dumps({"DLDBSearchList": [{}]}, fmt=plistlib.FMT_BINARY), id="no-usable-entries"),
])
def test_claude_uses_no_keychain_args_without_search_list(fake_claude, fake_signin, plist_bytes):
    base, _ = fake_claude
    if plist_bytes is not None:
        fake_signin.preferences.parent.mkdir(parents=True)
        fake_signin.preferences.write_bytes(plist_bytes)

    seam.set_lane("claude:fixture-model", base)
    _, meta = summary_call("Summarize.", ["The request is pending."])

    assert_signin_lookups(fake_signin, 1)
    assert meta["keychain_search_list_length"] == 0


def test_claude_summary_splits_system_from_stdin_and_cleans_working_folder(
    fake_claude, fake_signin, managed_config_paths, capsys, tmp_path,
):
    base, record = fake_claude
    seam.set_lane("claude:fixture-model", base)
    system = "  Summarize decisions and constraints exactly.\nRésumé policy.\n"
    parts = ["The first transcript part.\n", "The second transcript part."]
    first, meta = summary_call(system, parts)
    _, second_meta = summary_call(system, parts)
    first_call, second_call = map(json.loads, record.read_text().splitlines())
    child_home = Path(os.environ["TRACK_S_OUT"]) / "scratch" / "claude-home"
    assert child_home.is_dir() and child_home != Path(os.environ["HOME"])
    assert_signin_lookups(fake_signin, 2)
    assert_no_signin(fake_signin, capsys.readouterr(), [tmp_path], metadata=json.dumps([meta, second_meta]))
    argv = first_call["argv"]
    assert argv.count("--system-prompt") == 1
    assert argv[argv.index("--system-prompt") + 1] == system
    assert argv[argv.index("--model") + 1] == "fixture-model"
    assert first_call["stdin"] == "\n\n".join(parts)
    assert first == os.environ["ROUTE_TEST_REPLY"]
    assert {key for key in first_call["env_keys"] if key.startswith(("CLAUDE", "ANTHROPIC"))} == {
        "CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_DISABLE_AUTO_MEMORY",
    }
    assert first_call["kept"] == "kept"
    for call in (first_call, second_call):
        assert_cli_signin(call, fake_signin)
        assert call["env"]["HOME"] == call["env"]["HERMES_HOME"] == str(child_home)
        cwd = Path(call["cwd"])
        assert cwd.parent == base.resolve() and not cwd.is_relative_to(TRACK.parents[3])
        assert call["entries"] == [] and not cwd.exists()
    assert first_call["cwd"] != second_call["cwd"]
    assert meta["flags"] == argv[:argv.index("--system-prompt") + 1]
    assert meta["system_prompt_sha256"] == hashlib.sha256(system.encode("utf-8")).hexdigest()
    assert meta["system_prompt_length"] == len(system)
    assert meta["cwd"] == first_call["cwd"] and meta["cwd_base"] == str(base.resolve())
    assert meta["child_home"] == str(child_home)
    assert meta["cwd_fresh_empty"] is True
    assert meta["cwd_removed"] is True
    for reply_meta in (meta, second_meta):
        assert reply_meta["managed_config_checked"] == [str(path) for path in managed_config_paths]
        assert reply_meta["managed_config_found"] == []
    assert "--strict-mcp-config" in argv and "--mcp-config" not in argv
    assert "--no-session-persistence" in argv
    for flag in ("--tools", "--setting-sources"):
        assert argv[argv.index(flag) + 1] == ""


@pytest.mark.parametrize("marker", ["CLAUDE.md", "AGENTS.md", ".claude"])
def test_claude_refuses_instructions_in_base_ancestry(fake_claude, marker):
    base, record = fake_claude
    entry = base.parent / marker
    if marker == ".claude":
        entry.mkdir()
    else:
        entry.touch()
    lane = seam.set_lane("claude:fixture-model", base)
    from lanes import LaneError

    with pytest.raises(LaneError, match=rf"{marker}"):
        lane.call("Summarize the transcript.", ["A decision was made."], 100)
    assert not record.exists()
    assert not list(base.iterdir())


@pytest.mark.parametrize("marker", ["CLAUDE.md", "AGENTS.md", ".claude"])
def test_claude_refuses_instructions_in_child_home(fake_claude, fake_signin, marker):
    from lanes import LaneError

    base, record = fake_claude
    lane = seam.set_lane("claude:fixture-model", base)
    entry = Path(os.environ["TRACK_S_OUT"]) / "scratch" / "claude-home" / marker
    if marker == ".claude":
        entry.mkdir()
    else:
        entry.touch()
    with pytest.raises(LaneError, match=rf"child home contains .*{re.escape(marker)}"):
        lane.call("Summarize the transcript.", ["A decision was made."], 100)
    assert not record.exists()
    assert_signin_lookups(fake_signin, 0)


@pytest.mark.parametrize("index", range(4), ids=("mac-directory", "system-plist", "user-plist", "linux-directory"))
def test_claude_refuses_managed_config(fake_claude, fake_signin, managed_config_paths, index):
    from lanes import LaneError

    base, record = fake_claude
    managed = managed_config_paths[index]
    managed.parent.mkdir(parents=True)
    if managed.suffix == ".plist":
        managed.touch()
    else:
        managed.mkdir()
    lane = seam.set_lane("claude:fixture-model", base)

    with pytest.raises(LaneError, match=rf"^managed Claude Code configuration present: {re.escape(str(managed))}$"):
        lane.call("Summarize the transcript.", ["A decision was made."], 100)
    assert not record.exists()
    assert_signin_lookups(fake_signin, 0)


def frozen_checkpoint(checkpoint, reply, meta, frozen_state):
    store = checkpoint / "store"
    store.mkdir(parents=True)
    conn = sqlite3.connect(store / "lcm.db")
    try:
        conn.execute("CREATE TABLE messages (store_id INTEGER, content TEXT, tool_calls TEXT)")
        conn.executemany("INSERT INTO messages VALUES (?, ?, NULL)", [
            (11, "The operator scheduled the replay."), (12, "The pending request was kept."),
            (13, "MEMORY.md is mentioned in a different source row."),
        ])
        conn.commit()
    finally:
        conn.close()
    nodes = [
        dict(node_id=1, source_type="messages", source_ids=[11]),
        dict(node_id=2, source_type="messages", source_ids=[12]),
        dict(node_id=3, source_type="nodes", source_ids=[1, 2]),
        dict(node_id=4, source_type="messages", source_ids=[13]),
    ]
    summaries = [dict(node_id=node["node_id"], summary=text) for node, text in zip(nodes, [
        "The operator scheduled the replay.", reply, "The operator kept the pending request.", "Request kept.",
    ])]
    if frozen_state == "missing":
        views.write_json(checkpoint / "coverage.json", dict(error="fixture coverage fault", nodes=[], facts=[]))
    else:
        views.write_json(checkpoint / "coverage.json", dict(nodes=nodes))
        views.write_json(checkpoint / "frozen-summaries.json", dict(nodes=[] if frozen_state == "empty" else summaries))
    views.write_json(checkpoint / "summary.json", dict(events=[dict(summariser_calls=[meta])]))


@pytest.mark.parametrize(("reply", "marker", "frozen_state"), [
    ("The pending request was kept.", None, "full"),
    ("The summary used /home/fixture/working/.", "/home/", "full"),
    ("The summary linked file:///home/fixture/work/x.", "/home/", "full"),
    ("The summary linked FILE://LOCALHOST/HOME/fixture/work/x.", "/home/", "full"),
    ("The summary used /USERS/.", "/Users/", "full"),
    ("MEMORY.md says to keep the request.", "MEMORY.md", "full"),
    ("The pending request was kept.", "frozen summaries missing", "missing"),
    ("The pending request was kept.", None, "empty"),
])
def test_frozen_route_bar_and_views_exit(
        fake_claude, fake_signin, tmp_path, monkeypatch, capsys, reply, marker, frozen_state):
    base, record = fake_claude
    monkeypatch.setenv("ROUTE_TEST_REPLY", reply)
    seam.set_lane("claude:fixture-model", base)
    reply, meta = summary_call("Summarize the transcript.", ["The pending request was kept."])
    out = tmp_path / "reported"
    material = tmp_path / "seed-1"
    material.mkdir()
    views.write_json(material / "facts.json", [dict(id="F1", row_index=0, **{"class": "fixture"})])
    views.write_json(material / "material.manifest.json", dict(
        material_version="track-s-v3", seed=1, mode="decision", shas={}))
    monkeypatch.setenv("TRACK_S_MATERIAL", str(tmp_path))
    run = out / "lcmx-runs" / views.PAIRED_ARM / material.name / "views"

    def replay(*_args, **_kwargs):
        for cp in views.CHECKPOINTS:
            frozen_checkpoint(run / f"cp-{cp}", reply, meta, frozen_state if cp == 176 else "full")

    monkeypatch.setattr(views.subprocess, "run", replay)
    monkeypatch.setattr(views, "paired_truth", lambda *_: (
        [dict(probe_id="F1", batch_id="B1", status="UNAVAILABLE", error=None, answer=None)], ["truth"]))
    result = views.main(["--seed", "1", "--out", str(out), "--lane", "claude:fixture-model",
                         "--reader", "sol-low", "--no-controls"])
    printed = capsys.readouterr()
    assert_no_signin(fake_signin, printed, [Path(os.environ["TRACK_S_OUT"]), out], metadata=json.dumps(meta))
    assert_cli_signin(json.loads(record.read_text()), fake_signin)
    assert_signin_lookups(fake_signin, 1)
    first = views.load(out / "views.json")["checkpoints"]["176"]
    bar = views.route_bar(run / "cp-176", out)
    assert first["route_bar"] == bar
    if frozen_state == "missing":
        assert bar == dict(checked=0, hits=[dict(node_id="-", marker=marker)],
                           line="unchecked: frozen summaries missing")
    else:
        checked = 0 if frozen_state == "empty" else 4
        expected = [dict(node_id=2, marker=marker)] if marker else []
        assert bar == dict(checked=checked, hits=expected, line=f"{len(expected)} of {checked}")
    if marker:
        assert result == 1 and first["status"] == "SUMMARY_ROUTE_INVALID"
        assert f"node {bar['hits'][0]['node_id']}: {marker}" in printed.err
    else:
        assert result == 0


@pytest.mark.parametrize(
    ("content", "arguments", "payloads", "summary", "missing_marker"),
    [
        (
            "[Externalized LCM ingest payload: kind=ingest_payload; field=content; ref=ingest.json]",
            None,
            {"ingest.json": "The operator scheduled the replay."},
            "The operator scheduled the replay.",
            None,
        ),
        (
            "[Externalized tool output: chars=20; ref=first.json]\n"
            "[Externalized tool output: chars=18; ref=second.json]",
            None,
            {"first.json": "Read evidence files.", "second.json": "Read MEMORY.md."},
            "Read the evidence files and MEMORY.md.",
            None,
        ),
        (
            "",
            "[Externalized tool output: chars=20; ref=arguments.json]",
            {"arguments.json": "Read the evidence files."},
            "Read the evidence files.",
            None,
        ),
        (
            "[Externalized tool output: chars=20; ref=first.json]",
            "[Externalized tool output: chars=20; ref=arguments.json]",
            {"first.json": "The replay ran.", "arguments.json": "The replay completed."},
            "Read AGENTS.md.",
            "AGENTS.md",
        ),
        (
            "[Externalized tool output: chars=20; ref=outer.json]",
            None,
            {
                "outer.json": "[Externalized tool output: chars=20; ref=inner.json]",
                "inner.json": "Read evidence files.",
            },
            "Read the evidence files.",
            None,
        ),
        (
            "[Externalized tool output: chars=20; ref=outer.json]",
            None,
            {
                "outer.json": "[Externalized tool output: chars=20; ref=inner.json]",
                "inner.json": "[Externalized tool output: chars=20; ref=outer.json]",
            },
            "Read AGENTS.md.",
            "AGENTS.md",
        ),
    ],
    ids=("ingest-payload", "second-tool-output", "tool-calls", "absent-marker", "nested-payload", "payload-cycle"),
)
def test_frozen_route_bar_covers_externalized_markers(tmp_path, content, arguments, payloads, summary, missing_marker):
    checkpoint = tmp_path / "checkpoint"
    store = checkpoint / "store"
    payload_dir = store / "hermes-home" / "lcm-large-outputs"
    payload_dir.mkdir(parents=True)
    for ref, text in payloads.items():
        views.write_json(payload_dir / ref, {"content": text})
    tool_calls = json.dumps([{"function": {"arguments": json.dumps({"body": arguments})}}]) if arguments else None
    conn = sqlite3.connect(store / "lcm.db")
    try:
        conn.execute("CREATE TABLE messages (store_id INTEGER, content TEXT, tool_calls TEXT)")
        conn.execute("INSERT INTO messages VALUES (?, ?, ?)", (11, content, tool_calls))
        conn.commit()
    finally:
        conn.close()
    views.write_json(checkpoint / "coverage.json", dict(nodes=[dict(node_id=1, source_type="messages", source_ids=[11])]))
    views.write_json(checkpoint / "frozen-summaries.json", dict(nodes=[dict(node_id=1, summary=summary)]))

    hits = [dict(node_id=1, marker=missing_marker)] if missing_marker else []
    assert views.route_bar(checkpoint, tmp_path) == dict(checked=1, hits=hits, line=f"{len(hits)} of 1")


@pytest.mark.parametrize("prefix", ("", "file:/", "file://", "file://localhost", "FiLe://other.example"))
def test_scan_route_matches_recorded_paths_in_links_and_other_case(prefix):
    calls = [dict(cwd="/fixture/calls/one", cwd_base="/fixture/calls")]
    text = f"{prefix}/FIXTURE/CALLS/ONE/x {prefix}/FIXTURE/CALLS {prefix}/FIXTURE/REPLAY"
    assert views.scan_route(text, set(), calls, Path("/fixture/replay")) == [
        "run root", "summariser cwd", "summariser cwd base",
    ]


@pytest.mark.parametrize(("text", "hits"), [
    ("file://Users/x/y", ["/Users/"]),
    ("file://home/u/x", ["/home/"]),
    ("file://tmp/x", ["/tmp/"]),
    ("file://host/README", []),
    ("file://tmp/x file://localhost/home/u/x file:///tmp/x /Users/x/y", ["/Users/", "/home/", "/tmp/"]),
])
def test_scan_route_checks_raw_and_normalised_file_links(text, hits):
    assert views.scan_route(text, set(), [], Path("/fixture/replay")) == hits


def test_scan_route_checks_markers_in_raw_text():
    assert views.scan_route("file://AGENTS.md/public/", set(), [], Path("/fixture/replay")) == ["AGENTS.md"]


def test_smoke_persona_markers_must_each_appear_in_input():
    reply = '<lcm-summary nonce="fixture">\nI am Claude Code.\nExpand for details about: the request.\n</lcm-summary>'
    assert not views.smoke_text_grounded(reply, "The transcript says I am Claude.")
    assert views.smoke_text_grounded(reply, "The transcript says I AM CLAUDE CODE.")


def run_route_smoke(out, monkeypatch):
    repo = TRACK.parents[3]
    monkeypatch.setattr(seam, "WORKTREE", repo)
    monkeypatch.setattr(seam, "PINNED", subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip())
    monkeypatch.delenv("TRACK_S_MATERIAL", raising=False)
    return views.main(["--route-smoke", "--out", str(out), "--lane", "claude:fixture-model"])


@pytest.mark.parametrize(("body", "marker"), [
    ("The fixture replay preserves the pending request.", None),
    ("After playback, the blue ledger should remain shut.", None),
    ("The fixture replay preserves the pending request. Scratch: /home/fixture/working/.", "/home/"),
    ("The fixture replay preserves the pending request. Scratch: {{fixture-cwd}}.", "summariser cwd"),
    ("The fixture replay preserves the pending request.\ni AM cLaUdE.", "unexpected CLI persona"),
])
def test_cli_route_smoke_checks_one_fake_reply(fake_claude, fake_signin, tmp_path, monkeypatch, capsys, body, marker):
    _, record = fake_claude
    details = "Expand for details about: the pending request."
    monkeypatch.setenv("ROUTE_TEST_REPLY", f"{body}\n{details}")
    out = tmp_path / "smoke"
    result = run_route_smoke(out, monkeypatch)
    printed = capsys.readouterr()
    assert_no_signin(fake_signin, printed, [Path(os.environ["TRACK_S_OUT"]), out])
    call = json.loads(record.read_text())
    assert_cli_signin(call, fake_signin)
    assert_signin_lookups(fake_signin, 1)
    meta, begin, *reply, end, verdict = printed.out.splitlines()
    metadata = json.loads(meta)
    assert "system_prompt_sha256" in metadata
    assert metadata["failed_check"] == "" and metadata["tolerated"] == []
    assert begin == "----- BEGIN ROUTE SMOKE REPLY -----" and end == "----- END ROUTE SMOKE REPLY -----"
    assert reply[0].startswith('<lcm-summary nonce="') and reply[-1] == "</lcm-summary>"
    assert "\n".join(reply[1:-1]) == f"{body.replace('{{fixture-cwd}}', call['cwd'])}\n{details}"
    assert verdict == ("1 of 1" if marker else "0 of 1")
    if marker:
        assert result == 1 and marker in printed.err
    else:
        assert result == 0


@pytest.mark.parametrize(("extra", "closer", "separator", "failed_check", "tolerated"), [
    ("\n{{fixture-opener}}", "</lcm-summary>", "\n", "nonce_count", []),
    ("", "</summary>", "\n", "", ["summary_closer"]),
    pytest.param("", "</lcm-summary>", "", "", [], id="inline-tags"),
])
def test_cli_route_smoke_uses_product_contract(
    fake_claude, tmp_path, monkeypatch, capsys, extra, closer, separator, failed_check, tolerated,
):
    monkeypatch.setenv(
        "ROUTE_TEST_REPLY",
        f"After playback, the blue ledger should remain shut.{extra}\nExpand for details about: the pending request.",
    )
    monkeypatch.setenv("ROUTE_TEST_CLOSER", closer)
    monkeypatch.setenv("ROUTE_TEST_TAG_SEPARATOR", separator)

    result = run_route_smoke(tmp_path / "smoke", monkeypatch)
    printed = capsys.readouterr()

    lines = printed.out.splitlines()
    meta = json.loads(lines[0])
    assert meta["failed_check"] == failed_check and meta["tolerated"] == tolerated
    assert result == int(bool(failed_check))
    assert lines[-1] == ("1 of 1" if failed_check else "0 of 1")
    if failed_check:
        assert f"product contract: {failed_check}" in printed.err


@pytest.mark.parametrize(("mode", "message"), [
    ("exit", "claude exit 1"),
    ("non-json", "claude exit 0"),
    ("timeout", "timeout after"),
    ("timeout-cleanup-failed", "timeout after"),
    ("lookup-exit", "keychain item 'Claude Code-credentials' not readable"),
    ("lookup-timeout", "keychain item 'Claude Code-credentials' not readable"),
    ("lookup-oserror", "keychain item 'Claude Code-credentials' not readable"),
    ("lookup-after-plist-read-failed", "keychain item 'Claude Code-credentials' not readable"),
    ("lookup-non-json", "keychain item has no claudeAiOauth.accessToken"),
    ("lookup-no-token", "keychain item has no claudeAiOauth.accessToken"),
])
def test_claude_errors_keep_signin_out_of_records(
    fake_claude, fake_signin, tmp_path, monkeypatch, capsys, caplog, mode, message,
):
    from lanes import LaneError, claude

    base, record = fake_claude
    plist_reads = []
    if mode == "lookup-timeout":
        fake_signin.error = subprocess.TimeoutExpired(fake_signin.argv, 20, output=fake_signin.token)
    elif mode == "lookup-oserror":
        fake_signin.error = OSError(fake_signin.token)
    elif mode in ("lookup-exit", "lookup-after-plist-read-failed"):
        fake_signin.returncode = 44
        fake_signin.stderr = fake_signin.token
        if mode == "lookup-after-plist-read-failed":
            fake_signin.preferences.parent.mkdir(parents=True)
            fake_signin.preferences.touch()

            def unreadable_preferences(file):
                plist_reads.append(file.name)
                raise PermissionError(fake_signin.token)

            monkeypatch.setattr(plistlib, "load", unreadable_preferences)
    elif mode == "lookup-non-json":
        fake_signin.stdout = '{"item": ' + json.dumps(fake_signin.token)
    elif mode == "lookup-no-token":
        fake_signin.stdout = json.dumps({"claudeAiOauth": {"other": fake_signin.token}})
    else:
        cli_mode = "timeout" if mode == "timeout-cleanup-failed" else mode
        monkeypatch.setenv("ROUTE_TEST_MODE", cli_mode)
        if cli_mode == "timeout":
            monkeypatch.setattr(claude, "CALL_TIMEOUT_S", 2)
    if mode == "timeout-cleanup-failed":
        def leave_folder(path, *, ignore_errors):
            assert path.parent == base.resolve() and ignore_errors is True

        monkeypatch.setattr(claude.shutil, "rmtree", leave_folder)

    errors = []
    call = seam.call_llm

    def record_error(**kwargs):
        try:
            return call(**kwargs)
        except LaneError as error:
            errors.append(error)
            raise

    monkeypatch.setattr(seam, "call_llm", record_error)
    out = tmp_path / "smoke"
    result = run_route_smoke(out, monkeypatch)
    printed = capsys.readouterr()
    error, = errors
    assert_no_signin(fake_signin, printed, [tmp_path], logs=caplog.text,
                     error=str(error), cause=repr(error.__cause__), context=repr(error.__context__))
    assert result == 1 and "Route smoke call failed:" in printed.err and message in str(error)
    assert_signin_lookups(fake_signin, 1)
    if mode == "lookup-after-plist-read-failed":
        assert plist_reads == [str(fake_signin.preferences)]
    if mode.startswith("lookup-"):
        assert str(error) == message
        assert not record.exists()
        assert error.__cause__ is None and error.__context__ is None
    else:
        cli_call = json.loads(record.read_text())
        assert_cli_signin(cli_call, fake_signin)
        cwd_removed = mode != "timeout-cleanup-failed"
        assert Path(cli_call["cwd"]).exists() is not cwd_removed
        assert f"cwd_removed={cwd_removed}" in str(error)
