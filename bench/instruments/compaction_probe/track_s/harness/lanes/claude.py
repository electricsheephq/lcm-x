"""claude -p lane (optional): isolated CLAUDE_CONFIG_DIR, scrubbed CLAUDE*/ANTHROPIC* env, keychain OAuth token
passed only in the child's env (never printed/logged/written) — the `reference_claude_p_automation_auth` pattern."""
from __future__ import annotations

import getpass
import hashlib
import json
import os
import plistlib
import pwd
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from . import CALL_TIMEOUT_S, Lane, LaneError, Reply

MODEL = "claude-opus-5-5"
MANAGED_CONFIG_PATHS = (
    Path("/Library/Application Support/ClaudeCode"),
    Path("/Library/Managed Preferences/com.anthropic.claudecode.plist"),
    Path("/Library/Managed Preferences") / pwd.getpwuid(os.getuid()).pw_name / "com.anthropic.claudecode.plist",
    Path("/etc/claude-code"),
)


def _binary() -> str:
    """Use the caller's CLI selection or its PATH executable."""
    return os.environ.get("CLAUDE_BIN") or "claude"


def _keychain_search_list() -> list[str]:
    home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    try:
        with (home / "Library/Preferences/com.apple.security.plist").open("rb") as preferences:
            plist = plistlib.load(preferences)
    except Exception:
        # Malformed XML and binary plists can fail with different parser errors.
        return []

    entries = plist.get("DLDBSearchList") if isinstance(plist, dict) else None
    if not isinstance(entries, list):
        return []
    keychains = []
    for entry in entries:
        name = entry.get("DbName") if isinstance(entry, dict) else None
        if not isinstance(name, str) or not name:
            continue
        path = Path(f"{home}{name[1:]}" if name == "~" or name.startswith("~/") else name)
        try:
            if not path.is_file():
                path = Path(f"{path}-db")
                if not path.is_file():
                    continue
        except OSError:
            continue
        keychains.append(str(path))
    return list(dict.fromkeys(keychains))


class _OAuthToken(str):
    """Carry the search count while preserving the string token interface."""

    def __new__(cls, token: str, search_list_length: int):
        value = super().__new__(cls, token)
        value.search_list_length = search_list_length
        return value


def _oauth_token() -> _OAuthToken:
    keychains = _keychain_search_list()
    argv = ["security", "find-generic-password", "-s", "Claude Code-credentials",
            "-a", getpass.getuser(), "-w", *keychains]
    try:
        raw = subprocess.run(argv, capture_output=True, text=True, timeout=20)
    except (subprocess.TimeoutExpired, OSError):
        raw = None
    if raw is None or raw.returncode != 0:
        raise LaneError("keychain item 'Claude Code-credentials' not readable") from None
    try:
        token = json.loads(raw.stdout)["claudeAiOauth"]["accessToken"]
        if isinstance(token, str):
            return _OAuthToken(token, len(keychains))
    except (ValueError, KeyError, TypeError):
        pass
    # Raise outside the handler so the lookup exception is absent even from __context__.
    raise LaneError("keychain item has no claudeAiOauth.accessToken") from None


def _cwd_base() -> Path:
    base = Path(os.environ.get("TRACK_S_CLAUDE_CWD_BASE") or tempfile.gettempdir()).resolve()
    for folder in (base, *base.parents):
        for marker in ("CLAUDE.md", "AGENTS.md"):
            if (folder / marker).exists():
                raise LaneError(f"Claude working directory would inherit {folder / marker}")
        if (folder / ".claude").is_dir():
            raise LaneError(f"Claude working directory would inherit {folder / '.claude'}")
    return base


class ClaudeLane(Lane):
    name = "claude"

    def __init__(self):
        scratch = Path(os.environ["TRACK_S_OUT"]).resolve() / "scratch"
        self.cfg = scratch / "claude-config"
        self.cfg.mkdir(parents=True, exist_ok=True)
        (self.cfg / "settings.json").write_text("{}\n")
        self.home = scratch / "claude-home"
        self.home.mkdir(exist_ok=True)
        self.bin = _binary()

    def _call(self, system, user_parts, max_tokens) -> Reply:
        managed_config_checked = []
        for path in MANAGED_CONFIG_PATHS:
            if path.exists():
                raise LaneError(f"managed Claude Code configuration present: {path}")
            managed_config_checked.append(str(path))
        for marker in ("CLAUDE.md", "AGENTS.md", ".claude"):
            entry = self.home / marker
            if entry.exists() or entry.is_symlink():
                raise LaneError(f"Claude child home contains {entry}")
        base = _cwd_base()
        env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC"))}
        env.update(HOME=str(self.home), HERMES_HOME=str(self.home))
        env["CLAUDE_CONFIG_DIR"] = str(self.cfg)
        token = _oauth_token()
        env["CLAUDE_CODE_OAUTH_TOKEN"] = token
        env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
        flags = ["-p", "--model", MODEL, "--tools", "", "--strict-mcp-config",
                 "--no-session-persistence", "--setting-sources", "", "--safe-mode",
                 "--output-format", "json", "--system-prompt"]
        system = system if system is not None else ""
        t0 = time.monotonic()
        try:
            cwd = Path(tempfile.mkdtemp(prefix="track-s-claude-", dir=base))
        except OSError as exc:
            raise LaneError(f"cannot create Claude working directory under {base}: {exc.strerror}") from exc
        try:
            try:
                fresh_empty = not any(cwd.iterdir())
                if fresh_empty:
                    p = subprocess.run([self.bin, *flags, system], cwd=cwd, input="\n\n".join(user_parts),
                                       capture_output=True, encoding="utf-8", env=env, timeout=CALL_TIMEOUT_S)
            finally:
                shutil.rmtree(cwd, ignore_errors=True)
                cwd_removed = not cwd.exists()
        except subprocess.TimeoutExpired:
            raise LaneError(f"timeout after {CALL_TIMEOUT_S}s (cwd_removed={cwd_removed})", CALL_TIMEOUT_S)
        if not fresh_empty:
            raise LaneError(f"new Claude working directory is not empty (cwd_removed={cwd_removed})")
        dt = round(time.monotonic() - t0, 2)
        try:
            out = json.loads(p.stdout)
        except ValueError:
            raise LaneError(f"claude exit {p.returncode} (cwd_removed={cwd_removed}): {(p.stderr or p.stdout)[-300:]}", dt)
        if p.returncode != 0 or out.get("is_error"):
            raise LaneError(f"claude exit {p.returncode} (cwd_removed={cwd_removed}): {str(out.get('result'))[:300]}", dt)
        return Reply(out.get("result") or "", {
            "lane_model": MODEL, "latency_s": dt, "cli": self.bin, "max_tokens_enforced": False,
            "flags": flags, "system_prompt_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest(),
            "system_prompt_length": len(system), "cwd": str(cwd), "cwd_base": str(base),
            "cwd_fresh_empty": fresh_empty, "cwd_removed": cwd_removed, "child_home": str(self.home),
            "managed_config_checked": managed_config_checked, "managed_config_found": [],
            "keychain_search_list_length": getattr(token, "search_list_length", 0),
            "usage": out.get("usage"), "models_used": list((out.get("modelUsage") or {}).keys())})
