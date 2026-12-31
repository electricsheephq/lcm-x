"""Host-interpreter half of #1186 qualification; synthetic homes only.

No dependency preparation or model construction occurs in this probe. Mutating
admission is exercised exclusively by the harness through the native CLI.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

# Approved linux-x64 archive digests per pinned host commit (hosts.ci.json), read 2026-12-14 (#3586), for the
# v1.0.5 and 1eb1c8f2 pins 2026-12-16, for v1.0.7 2026-12-19, for v1.0.8 2026-12-22, for v1.1.0 2026-12-25 and for v1.1.2
# 2027-01-01. Each equals the host's pm/lock.json entry and the publisher's own checksum text; all seven pins lock the same
# two archives:
# - python cpython-3.14.9+20261021-x86_64-unknown-linux-gnu-install_only.tar.gz, dfa4c5a4..., matches
#   https://github.com/astral-sh/python-build-standalone/releases/download/20261021/SHA256SUMS
# - uv uv-x86_64-unknown-linux-gnu.tar.gz (0.13.5), f68d291c..., matches
#   https://github.com/astral-sh/uv/releases/download/0.13.5/uv-x86_64-unknown-linux-gnu.tar.gz.sha256
_LOCK_20261021 = {"python": "dfa4c5a40c47f338f41658017be550c72247c391e6bfb1fa4da03ebc8451abdf",
                  "uv": "f68d291c75783122dad58ab77def0e13f3233f358731db5d6d7e8715603b928f"}
APPROVED_ARCHIVES = {
    "0d1146454c1f98757ec420f14ab480c29dc8367e": _LOCK_20261021,  # upstream-v1.0.3
    "e84079c39520fd83a678a41cbeaab2c01dc4c114": _LOCK_20261021,  # upstream-v1.0.5
    "364f6582025d4c9c85690e1030924699f175b02d": _LOCK_20261021,  # upstream-v1.0.7
    "a6a705983d77be85fa50121eb5f7768f4f6c321d": _LOCK_20261021,  # upstream-v1.0.8
    "064c0c9df2d1df27a813b5978bcd11fd757dcb2d": _LOCK_20261021,  # upstream-v1.1.0
    "d8778557d325ba4ad5c7da02ec9717c7e7b72e66": _LOCK_20261021,  # upstream-v1.1.2
    "1eb1c8f2a3cec6c36792f89a80dffb2ffc00492e": _LOCK_20261021,  # upstream-main
}


def state() -> dict:
    from pm.environments import (
        committed_venv, install_state_dir, project_python, runtime_facts_path, selected_venv,
    )
    from pm.paths import repo_root
    root = repo_root()
    facts = runtime_facts_path(root)
    fact = json.loads(facts.read_text()).get("packages", {}).get("venv", {}) if facts.exists() else {}
    return {
        "stamp": fact.get("stamp"), "environment": str(selected_venv(root)),
        "state_dir": str(install_state_dir(root)),
        "python": str(project_python(root)), "committed": committed_venv(root) is not None,
    }


def stamp_inputs() -> dict:
    """What the host's ``Venv.expected_stamp`` (pm/packages.py) hashes, read without a sync or a build: the
    recorded and carried extras, the uv.lock and packaging digests, the Python lock and target, and each workspace
    member with the identity or key ``members_stamp`` (pm/workspace.py) counts it under. Reported, never compared."""
    try:
        from pm.environments import runtime_facts_path
        from pm.install import _carried
        from pm.lock import Lockfile
        from pm.packages import _layout_digest, _uv_lock_digest
        from pm.paths import lockfile_path, repo_root
        from pm.plugin_declarations import read_python_declaration
        from pm.registry import get_package
        from pm.store import current_target
        from pm.workspace import _member_key, _shared_member_inputs, _shared_member_key, build_member_dirs, member_sources
        facts = runtime_facts_path(repo_root())
        fact = json.loads(facts.read_text()).get("packages", {}).get("venv", {}) if facts.exists() else {}
        package = get_package("venv")
        recorded = list(fact.get("extras", []))
        enabled = sorted(set(_carried(package, recorded)))
        lock, target = Lockfile(lockfile_path()), current_target()
        members = []
        for identity, entry in sorted(member_sources(build_member_dirs(enabled)).items()):
            declaration = read_python_declaration(entry)
            inputs = _shared_member_inputs(declaration)
            members.append({"identity": str(identity), "source": str(entry), "shared": inputs is not None,
                            "key": _member_key(identity) if inputs is None else _shared_member_key(identity, inputs),
                            "requirements": [str(r) for r in declaration.install_requirements]})
        return {"recorded_stamp": fact.get("stamp"), "expected_stamp": package.expected_stamp(enabled),
                "recorded_extras": recorded, "carried_extras": enabled,
                "uv_lock_sha256": _uv_lock_digest(package.project_root() / "uv.lock").hex(),
                "layout_sha256": _layout_digest(package.project_root()).hex(),
                "python_lock": [lock.version("python"), target,
                                [a["sha256"] for a in lock.artifacts("python", target)]],
                "members": members}
    except Exception as exc:  # diagnostics only: a host without one of these names reports why
        return {"error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    mode = sys.argv[1]
    if mode == "scan":
        from hermes_cli.plugins_cmd import _scan_on_install_enabled
        from tools.plugin_guard import scan_plugin
        result = scan_plugin(Path(sys.argv[2]), source="qualification")
        print(json.dumps({"scanner_enabled": _scan_on_install_enabled(),
                          "verdict": result.verdict,
                          "findings": [{"file": f.file, "rule": f.pattern_id}
                                       for f in result.findings]}))
        return
    if mode == "locked-tools":
        import hashlib
        import os
        from pm.install import ensure
        from pm.paths import store_root
        from pm.store import Store
        import subprocess
        from pm.paths import repo_root
        assert os.environ.get("LCM_1186_HOSTED") == "1", "hosted CI only"
        host = subprocess.check_output(["git", "-C", str(repo_root()), "rev-parse", "HEAD"], text=True).strip()
        assert host in APPROVED_ARCHIVES, f"no approved archive digests for host commit {host}"
        expected = APPROVED_ARCHIVES[host]
        lock = json.loads((Path(__import__("pm").__file__).parent / "lock.json").read_text())
        for name, digest in expected.items():
            assert lock["packages"][name]["artifacts"]["linux-x64"]["sha256"] == digest
        verified = []
        store = Store(store_root())
        for name, digest in expected.items():
            artifact = lock["packages"][name]["artifacts"]["linux-x64"]
            with store.scratch() as scratch:
                archive = store.fetch(artifact["url"], digest, scratch)
                assert hashlib.sha256(archive.read_bytes()).hexdigest() == digest
            # Host ensure consumes the verified fetch entry and removes its
            # archive after publication; hash before use, not after cleanup.
            ensure(name, explicit=True)
            verified.append({"tool": name, "sha256": digest, "verified": True})
        print(json.dumps({"archives": verified}))
        return
    if mode == "preflight":
        from pm._uv import _toolchain
        from pm.runtime import _resident_runtime
        print(json.dumps({"locked_tools_ready": _resident_runtime() is not None
                          or _toolchain(realize=False) is not None}))
        return
    if mode == "state":
        print(json.dumps(state()))
        return
    if mode == "stamp-inputs":
        print(json.dumps(stamp_inputs()))
        return
    if mode == "lease":
        from hermes_cli.runtime_state import lease_generation
        release = lease_generation(Path(state()["environment"]))
        print("LEASE_READY", flush=True)
        try:
            sys.stdin.read()
        finally:
            release()
        return
    if mode == "leases":
        from hermes_cli.runtime_state import leases_held
        root = Path(state()["state_dir"]) / "environments"
        print(json.dumps({p.name: leases_held(p) for p in root.iterdir() if p.is_dir()}))
        return

    # The harness chooses the committed PM generation's interpreter after
    # admission. Bootstrap also applies the host's normal activation/path rules.
    if len(sys.argv) > 2:
        assert Path(sys.prefix).resolve() == Path(sys.argv[2]).resolve(), (
            "probe did not start in the selected PM generation", sys.prefix, sys.argv[2])
    import hermes_bootstrap  # noqa: F401
    from hermes_cli import plugins as plugins
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    core = manager._plugins.get("hermes-lcm-x")
    companion = manager._plugins.get("hermes-lcm-x-local-embeddings")
    result = {
        "runtime_prefix": sys.prefix, "runtime_executable": sys.executable,
        "core_enabled": bool(core and core.enabled), "core_error": getattr(core, "error", None),
        "companion_enabled": bool(companion and companion.enabled),
        "companion_error": getattr(companion, "error", None),
        "fastembed_spec": importlib.util.find_spec("fastembed") is not None,
    }
    if mode == "import":
        import fastembed
        result["fastembed_imported"] = bool(fastembed)
    elif mode in {"fts", "hint"}:
        assert not result["fastembed_spec"], "this home must start without fastembed"
        engine = manager._context_engine
        assert engine is not None, result
        token = "quartzneedle1186"
        history = [{"role": "user", "content": f"The synthetic codeword is {token}."},
                   {"role": "assistant", "content": f"Recorded {token}."}]
        plugins.invoke_hook(
            "post_llm_call", session_id="dependency-fixture", task_id="fixture", turn_id="one",
            user_message=history[0]["content"], assistant_response=history[1]["content"],
            conversation_history=history, model="synthetic", platform="cli",
        )
        result["recall"] = json.loads(engine.handle_tool_call(
            "lcm_recall", {"query": token, "include": "verbatim", "limit": 5}))
        if mode == "hint":
            plugins.invoke_hook(  # the next turn's ingest notes in the store that the agent got the hint
                "post_llm_call", session_id="dependency-fixture", task_id="fixture", turn_id="two",
                user_message="Thanks.", assistant_response="Welcome.", model="synthetic", platform="cli",
                conversation_history=[*history, {"role": "user", "content": "Thanks."},
                                      {"role": "assistant", "content": "Welcome."}],
            )
            print(json.dumps({"setup_hint": result["recall"].get("setup_hint"), "degraded": result["recall"].get("degraded"),
                              "fastembed_spec": result["fastembed_spec"]}))
            return
        result["doctor"] = json.loads(engine.handle_tool_call("lcm_doctor", {}))
        assert token in json.dumps(result["recall"]), result
        assert result["recall"].get("degraded") is True, result
        assert f"HERMES_HOME={engine._hermes_home} hermes -p default plugins enable hermes-lcm-x-local-embeddings" in json.dumps(result["doctor"]), result
    else:
        raise ValueError(mode)
    assert result["core_enabled"] and not result["core_error"], result
    print(json.dumps(result))


if __name__ == "__main__":
    main()
