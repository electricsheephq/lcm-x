"""The real route (R1 to R9): one ``claude -p`` session for each case and arm, the model given only the arm's tools
through the gate's tool server, and a tool-less ``claude -p`` call as the judge.

Each child gets an environment built from nothing (R4): PATH, the real home (from the password database), the locale,
its own temp folder, the user, and the privacy switches; no variable of the surrounding process whose name starts with
ANTHROPIC_ or CLAUDE_. Its working folder is a new folder with a random name under the system's temp folder (R9.2).
The session's first message must list the gate's tools and server and nothing else (R3); the result event decides
the outcome, never the exit code (R9.6); every reply, tool-call argument, tool answer, judge answer and error text is
scanned before it is written: the account's email, the working folder's path and the OS version string become a fixed
mark, counted (R9.3). The email is held in memory only: it is never written, logged, hashed into a file or put into
an exception's text."""

import json
import os
import platform
import pwd
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import threading
import time
from hashlib import sha256
from pathlib import Path

from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError

from .marks import Judge
from .reader import LIMIT, OMITTED, SessionResult, SessionRoute

MODEL = "claude-opus-5-5"
SERVER = "store"  # one server name for every arm (R2)
PREFIX = f"mcp__{SERVER}__"
MARK = "[hidden by the harness]"
SWITCHES = {"DISABLE_TELEMETRY": "1", "DISABLE_ERROR_REPORTING": "1",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "CLAUDE_CODE_SKIP_PROMPT_HISTORY": "1"}
LOCALE = "en_US.UTF-8"
STOP_GRACE = (10.0, 5.0)  # after an interrupt, after a termination; then the child is killed
PERSISTED = "<persisted-output>"  # the command line's preview in place of a long tool answer (R9.5)
JUDGE_SYSTEM = ("You mark one reply to a question against the expected answer and, where given, the stale answer it "
                "replaced. Give exactly one of the marks offered, as the schema asks.")


class RouteError(RuntimeError):
    """A failed session or judge call. Its text is scanned; ``usage`` holds what the provider reported."""

    def __init__(self, cause, usage=None):
        super().__init__(cause)
        self.usage = usage or {}


def real_home():
    return pwd.getpwuid(os.getuid()).pw_dir


def system_temp():
    """The system's temp folder, not one a surrounding variable names (which may name the person or the project)."""
    try:
        found = os.confstr("CS_DARWIN_USER_TEMP_DIR")
    except (ValueError, OSError, AttributeError):
        found = None
    return found if found and os.path.isdir(found) else "/tmp"


def os_strings():
    """The OS version strings the command line writes into its environment block."""
    return [value for value in (f"{platform.system()} {platform.release()}", platform.release()) if value]


def child_env(claude, tmp):
    """R4: built from nothing; the only CLAUDE_ names are the fixed switches, none comes from the parent."""
    user = pwd.getpwuid(os.getuid()).pw_name
    env = {"PATH": f"{os.path.dirname(os.path.abspath(claude))}:/usr/bin:/bin", "HOME": real_home(),
           "LANG": LOCALE, "LC_ALL": LOCALE, "TMPDIR": str(tmp), "USER": user, "LOGNAME": user, **SWITCHES}
    if any(key.startswith(("ANTHROPIC_", "CLAUDE_")) and key not in SWITCHES for key in env):
        raise RehearsalError("the child's environment holds a variable it must not")
    return env


class Scrubber:
    """R9.3: each of ``hidden`` becomes MARK, counted; an email in any case of letters."""

    def __init__(self, hidden):
        self.hidden = sorted({value for value in hidden if isinstance(value, str) and len(value) >= 4},
                             key=len, reverse=True)
        self.pattern = re.compile("|".join(re.escape(value) for value in self.hidden), re.IGNORECASE) \
            if self.hidden else None

    def text(self, value):
        if not isinstance(value, str) or self.pattern is None:
            return value, 0
        return self.pattern.subn(MARK, value)

    def deep(self, value):
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            done = [self.deep(item) for item in value]
            return [item for item, _ in done], sum(n for _, n in done)
        if isinstance(value, dict):
            done = {self.text(key)[0]: self.deep(item) for key, item in value.items()}
            return {key: item for key, (item, _) in done.items()}, sum(n for _, n in done.values())
        return value, 0

    def __repr__(self):
        return f"Scrubber({len(self.hidden)} values)"


def private_write(path, text):
    with open(os.open(path, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600), "w", encoding="utf-8") as stream:
        stream.write(text)


class Account:
    """R5: the login the route runs under, checked before a run. The email stays in this object's memory; the
    identity kept for a continued run is a hash of the organization and the email, private."""

    def __init__(self, claude, kind, version, identity, email):
        self.claude, self.kind, self.version, self.identity = claude, kind, version, identity
        self.__email = email

    def secrets(self):
        return [self.__email] if self.__email else []

    def __repr__(self):
        return f"Account(kind={self.kind!r})"

    @classmethod
    def check(cls, claude):
        if not claude or not os.path.isfile(claude) or not os.access(claude, os.X_OK):
            raise RehearsalError("the command line `claude` was not found")
        tmp = tempfile.mkdtemp(dir=system_temp())
        try:
            env = child_env(claude, tmp)
            status = subprocess.run([claude, "auth", "status", "--json"], env=env, cwd=tmp, capture_output=True,
                                    text=True, timeout=60)
            version = subprocess.run([claude, "--version"], env=env, cwd=tmp, capture_output=True, text=True,
                                     timeout=60).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            raise RehearsalError("the command line's login check failed") from None
        finally:
            _remove_empty(tmp)
        try:
            found = json.loads(status.stdout)
        except ValueError:
            found = None
        if not isinstance(found, dict) or not found.get("loggedIn") or found.get("authMethod") != "claude.ai":
            raise RehearsalError("the command line is not signed in with a subscription login")
        email = found.get("email") if isinstance(found.get("email"), str) else ""
        identity = sha256(f"memory-experiment account\0{found.get('orgId')}\0{email}".encode()).hexdigest()
        return cls(claude, "claude.ai", version, identity, email)


def _remove_empty(path):
    """A folder of the route, removed only when it is empty (never a tree)."""
    try:
        os.rmdir(path)
    except OSError:
        pass


def session_folder(cwd):
    """The command line's own session folder for a working folder (names are counted there, no file is opened)."""
    return Path(real_home()) / ".claude" / "projects" / re.sub(r"[^A-Za-z0-9]", "-", os.path.realpath(cwd))


def count_files(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return 0
    return sum(len(files) for _, _, files in os.walk(folder))


def _content_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if isinstance(block, dict))
    return ""


class Child:
    """One ``claude -p`` process: its stream read as it comes, stopped on request by interrupt, termination and
    kill (R6.4)."""

    def __init__(self, command, env, cwd, stdin_text, on_event):
        self.proc = subprocess.Popen(command, env=env, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, start_new_session=True)
        self.on_event, self.events, self.errors, self.stopping = on_event, [], [], threading.Event()
        self.readers = [threading.Thread(target=self._read, daemon=True),
                        threading.Thread(target=self._drain, daemon=True)]
        for thread in self.readers:
            thread.start()
        try:
            self.proc.stdin.write(stdin_text)
            self.proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass

    def _read(self):
        for line in self.proc.stdout:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            self.events.append(event)
            try:
                self.on_event(event, self)
            except Exception:  # noqa: BLE001 - a broken handler stops the session, never the reader
                self.stop()

    def _drain(self):
        size = 0
        for line in self.proc.stderr:
            if size < 64_000:
                self.errors.append(line)
                size += len(line)

    def stop(self):
        """Interrupt, then terminate, then kill; nothing of a stopped session is counted as a reply."""
        if self.stopping.is_set():
            return
        self.stopping.set()
        threading.Thread(target=self._stop, daemon=True).start()

    def _stop(self):
        for sig, wait in ((signal.SIGINT, STOP_GRACE[0]), (signal.SIGTERM, STOP_GRACE[1]), (signal.SIGKILL, 5.0)):
            if self.proc.poll() is not None:
                return
            try:
                os.killpg(self.proc.pid, sig) if sig == signal.SIGKILL else self.proc.send_signal(sig)
            except (ProcessLookupError, PermissionError):
                return
            try:
                self.proc.wait(wait)
                return
            except subprocess.TimeoutExpired:
                continue

    def wait(self, seconds):
        """Wait up to ``seconds``; True when the child ended by itself."""
        try:
            self.proc.wait(max(0.0, seconds))
            ended = not self.stopping.is_set()
        except subprocess.TimeoutExpired:
            self.stop()
            ended = False
        self.proc.wait()
        for thread in self.readers:
            thread.join(10)
        return ended


def mapped_usage(result, first):
    """R8: the provider's usage as the harness counts it. Input that was not read from the cache, cache reads apart,
    output; the first request's whole input beside the harness's count of the prompt. A result without usage, or with
    none on an error, is "usage unknown"."""
    usage = (result or {}).get("usage") or {}
    numbers = {key: usage.get(key) if type(usage.get(key)) is int else 0 for key in (
        "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")}
    found = {"input_tokens": numbers["input_tokens"] + numbers["cache_creation_input_tokens"],
             "cached_tokens": numbers["cache_read_input_tokens"], "output_tokens": numbers["output_tokens"],
             "retries": 0, "sessions": 1}
    first = first or {}
    found["provider_prompt_tokens"] = sum(first.get(key) if type(first.get(key)) is int else 0 for key in (
        "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    found["usage_unknown"] = int(not usage or not any(numbers.values()))
    return found


class _Claude:
    """What the reader and the judge share: the command line, the account, the spacing between sessions and the
    private folder of raw streams."""

    def __init__(self, account, *, spacing=0.0, python=None):
        self.account, self.claude, self.spacing = account, account.claude, float(spacing)
        self.python = python or sys.executable
        self.child, self.cancelled, self.ended_at, self.last = None, threading.Event(), 0.0, None

    def scrubber(self, *paths):
        folders = [value for path in paths for value in (str(path), os.path.realpath(path), os.path.basename(path))]
        return Scrubber([*self.account.secrets(), *folders, *os_strings(), real_home()])

    def wait_turn(self):
        pause = self.ended_at + self.spacing - time.monotonic()
        if pause > 0:
            time.sleep(pause)

    def cancel(self):
        self.cancelled.set()
        child = self.child
        if child is not None:
            child.stop()

    def base_flags(self):
        return ["-p", "--model", MODEL, "--output-format", "stream-json", "--verbose", "--input-format", "text",
                "--tools", "", "--strict-mcp-config", "--permission-mode", "dontAsk", "--permission-prompts", "none",
                "--setting-sources", "", "--disable-slash-commands", "--no-session-persistence"]

    def run_child(self, flags, stdin_text, seconds, scrub, on_event, raw_path=None):
        """One child in a fresh working folder; returns (events, ended by itself, stderr scanned, files the command
        line kept for the folder)."""
        self.wait_turn()
        cwd = tempfile.mkdtemp(dir=system_temp())
        tmp = tempfile.mkdtemp(dir=system_temp())
        scrubber = scrub(cwd, tmp)
        folder = session_folder(cwd)
        try:
            if count_files(folder):
                raise RouteError("the command line's session folder for a new working folder is not empty")
            self.child = Child([self.claude, *flags], child_env(self.claude, tmp), cwd, stdin_text, on_event)
            if self.cancelled.is_set():
                self.child.stop()
            ended = self.child.wait(seconds)
            events, errors = self.child.events, "".join(self.child.errors)
            kept = count_files(folder)
            init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), {})
            auto = ((init.get("memory_paths") or {}).get("auto") or "") if isinstance(init, dict) else ""
            if auto and Path(auto).parent != folder:
                kept += count_files(Path(auto).parent)
            if raw_path is not None:
                lines = [scrubber.text(json.dumps(event, ensure_ascii=False))[0] for event in events]
                private_write(raw_path, "\n".join(lines) + "\n")
                private_write(str(raw_path) + ".stderr", scrubber.text(errors)[0])
            return events, ended, scrubber, kept
        finally:
            self.child, self.ended_at = None, time.monotonic()
            _remove_empty(cwd)
            _remove_empty(tmp)


class ClaudeReader(_Claude, SessionRoute):
    """The reader route ``claude-p``: one fresh, unsaved session for each case and arm (R1, R3, R4)."""
    name = "claude-p"

    def flags(self, config, system):
        return [*self.base_flags(), "--mcp-config", config, "--allowedTools", f"{PREFIX}*",
                "--max-turns", str(LIMIT + 2), "--system-prompt", system]

    def fingerprint(self):
        """The model, the command line's version, the exact flags, the account's private identity, the spacing."""
        shape = {"model": MODEL, "version": self.account.version, "flags": self.flags("<config>", "<system>"),
                 "switches": SWITCHES, "server": SERVER, "account": self.account.identity, "spacing": self.spacing}
        return sha256(json.dumps(shape, sort_keys=True).encode()).hexdigest()

    def server_config(self, spec_path, home):
        server = str(Path(__file__).resolve().with_name("gate_server.py"))
        return json.dumps({"mcpServers": {SERVER: {"command": self.python, "args": ["-I", "-B", server, spec_path],
                                                   "env": {"HOME": home, "HERMES_HOME": home}}}})

    def session(self, prompt, tools, spec, seconds):
        names = sorted(PREFIX + tool["name"] for tool in tools)
        work = Path(spec["private"])
        tag = secrets.token_hex(6)
        log_path, spec_path = work / f"gate-{tag}.jsonl", work / f"gate-{tag}.json"
        private_write(spec_path, json.dumps({**{k: v for k, v in spec.items() if k != "private"},
                                             "definitions": tools, "log": str(log_path)}))
        state = {"proof": None, "stop": None, "uses": {}, "results": [], "requests": [], "first": None,
                 "cli_refused": 0, "read": 0, "gate": []}

        def gate_entries():
            if not log_path.exists():
                return []
            with open(log_path, encoding="utf-8") as stream:
                stream.seek(state["read"])
                found = [json.loads(line) for line in stream.read().splitlines() if line.strip()]
                state["read"] = stream.tell()
            state["gate"] += [entry for entry in found if "started" not in entry]
            return found

        def on_event(event, child):
            kind = event.get("type")
            if kind == "system" and event.get("subtype") == "init":
                state["proof"] = proof_of_reader(event, names)
                if state["proof"]:
                    child.stop()
            elif kind == "assistant":
                message = event.get("message") or {}
                if message.get("id") not in state["requests"]:
                    state["requests"].append(message.get("id"))
                    if state["first"] is None:
                        state["first"] = message.get("usage") or {}
                for block in message.get("content") or []:
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        state["uses"][block.get("id")] = (block.get("name"), block.get("input"))
                        if not str(block.get("name")).startswith(PREFIX):
                            state["cli_refused"] += 1  # refused by the command line itself: the gate never saw it
            elif kind == "user":
                for block in (event.get("message") or {}).get("content") or []:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        state["results"].append((block.get("tool_use_id"), _content_text(block.get("content")),
                                                  bool(block.get("is_error"))))
                for entry in gate_entries():
                    if entry.get("stop") and not state["stop"]:
                        state["stop"] = entry["stop"]
                        child.stop()
                calls = (state["gate"][-1]["tool_calls"] if state["gate"] else 0) + state["cli_refused"]
                if calls > LIMIT and not state["stop"]:
                    state["stop"] = "call limit"
                    child.stop()

        command = self.flags(self.server_config(str(spec_path), spec["home"]), prompt.system)
        raw = work / f"stream-{tag}.jsonl"
        started = time.monotonic()
        events, ended, scrubber, kept = self.run_child(command, prompt.user, seconds, self.scrubber, on_event, raw)
        gate_entries()
        _remove_file(spec_path)
        result = next((e for e in reversed(events) if e.get("type") == "result"), None)
        usage = mapped_usage(result, state["first"])
        outcome, reply, cause = self.outcome(state, result, ended, kept, time.monotonic() - started, seconds)
        exchange, hidden = [], 0
        log = [{"request": i + 1} for i in range(len(state["requests"]))] + state["gate"]
        by_id = {use_id: (text, error) for use_id, text, error in state["results"]}
        served = [entry for entry in state["gate"] if "sha256" in entry]
        for use_id, (name, arguments) in state["uses"].items():
            text, error = by_id.get(use_id, ("", False))
            entry = {"name": name[len(PREFIX):] if str(name).startswith(PREFIX) else name,
                     "arguments": arguments if isinstance(arguments, dict) else {}, "result": text,
                     "refused": error or not str(name).startswith(PREFIX)}
            gated = next((g for g in served if g["sha256"] == sha256(text.encode()).hexdigest()), None)
            if gated is not None and gated.get("elided"):
                entry.update(name=OMITTED, arguments={})
            if gated is not None and gated.get("notice"):
                entry["notice"] = gated["notice"]
            entry, n = scrubber.deep(entry)
            hidden += n
            exchange.append(entry)
        if reply is not None:
            reply, n = scrubber.text(reply)
            hidden += n
        cause = scrubber.text(cause)[0] if cause else None
        if cause:  # private, scanned: why the session is not an answer
            log.append({"failed": outcome, "cause": cause})
        usage["hidden"] = hidden
        last = state["gate"][-1] if state["gate"] else {}
        gate = {key: last.get(key, 0) for key in ("tool_calls", "refused", "tool_bytes", "tool_seconds")}
        gate["tool_calls"] += state["cli_refused"]
        gate["refused"] += state["cli_refused"]
        size = len((prompt.system + prompt.user + json.dumps(tools)).encode("utf-8"))
        return SessionResult(outcome, reply, exchange, log, usage, gate, len(state["requests"]),
                             size * max(1, len(state["requests"])), cause)

    def outcome(self, state, result, ended, kept, took, seconds):
        """The result event decides (R9.6). Returns (outcome, reply, private cause)."""
        if state["proof"]:
            return "route error", None, state["proof"]
        if kept:
            return "route error", None, f"the command line kept {kept} files for the session"
        if any(text.startswith(PERSISTED) for _, text, _ in state["results"]):
            return "route error", None, "a tool answer was replaced by the command line's preview"
        if any(entry.get("stop") == "gate error" for entry in state["gate"]):
            return "route error", None, "the gate failed"
        if state["stop"] in ("call limit", "room used up"):
            return state["stop"], None, None
        if self.cancelled.is_set() or (not ended and took >= seconds):
            return "timeout", None, "the session was over its time limit"
        served = [entry["sha256"] for entry in state["gate"] if "sha256" in entry and "stop" not in entry]
        seen = [sha256(text.encode()).hexdigest() for use_id, text, _ in state["results"]
                if str(state["uses"].get(use_id, ("",))[0]).startswith(PREFIX)]
        if sorted(served) != sorted(seen):
            return "route error", None, "the tool answers the model saw are not the ones the gate gave"
        if result is None:
            return "route error", None, "the session gave no result"
        if result.get("subtype") != "success" or result.get("is_error") or not isinstance(result.get("result"), str):
            return "route error", None, f"the session ended with {result.get('subtype')}"
        return "reply", result["result"], None


def _remove_file(path):
    try:
        os.unlink(path)
    except OSError:
        pass


def proof_of_reader(init, names):
    """R3: the first message lists the gate's tools and server and nothing else; the cause when it does not."""
    servers = [(s.get("name"), s.get("status")) for s in init.get("mcp_servers") or [] if isinstance(s, dict)]
    problems = [
        sorted(init.get("tools") or []) != names and "tools",
        servers != [(SERVER, "connected")] and "tool servers",
        bool(init.get("skills")) and "skills",
        bool(init.get("slash_commands")) and "commands",
        init.get("apiKeySource") != "none" and "key source",
        init.get("model") != MODEL and "model",
        init.get("permissionMode") != "dontAsk" and "permission mode",
        any(not str(p.get("source", "")).endswith("@builtin") for p in init.get("plugins") or []
            if isinstance(p, dict)) and "plugins"]
    found = [problem for problem in problems if problem]
    return f"the session's first message lists more than the gate's tools ({', '.join(found)})" if found else None


def proof_of_judge(init):
    found = [p for p in (
        init.get("tools") != ["StructuredOutput"] and "tools", bool(init.get("mcp_servers")) and "tool servers",
        bool(init.get("skills")) and "skills", bool(init.get("slash_commands")) and "commands",
        init.get("apiKeySource") != "none" and "key source", init.get("model") != MODEL and "model") if p]
    return f"the judge's first message lists more than its schema tool ({', '.join(found)})" if found else None


def judge_text(item):
    """What the judge reads: what the scripted judge gets, in the same order, never the arm."""
    return (f"Question: {item['question']}\nExpected answer: {item['expected']}\n"
            f"Stale answer: {item['stale'] or '(none)'}\nReply: {item['reply']}\n"
            f"Marks: {'; '.join(item['marks'])}\nGive the one mark that fits the reply.")


class ClaudeJudge(_Claude, Judge):
    """The judge route ``claude-p`` (R7): one call for each reply, no tool and no tool server, the answer bound to
    the list of marks by a schema. ``last`` holds the usage, time and marks hidden of the latest call."""
    name = "claude-p"

    def flags(self, schema):
        return [*self.base_flags(), "--max-turns", "3", "--system-prompt", JUDGE_SYSTEM, "--json-schema", schema]

    def fingerprint(self):
        shape = {"model": MODEL, "version": self.account.version, "flags": self.flags("<schema>"),
                 "switches": SWITCHES, "account": self.account.identity, "spacing": self.spacing}
        return sha256(json.dumps(shape, sort_keys=True).encode()).hexdigest()

    def scrub(self, text):
        return Scrubber([*self.account.secrets(), *os_strings()]).text(text)[0]

    def mark(self, item, seconds=600.0):
        schema = json.dumps({"type": "object", "properties": {"mark": {"type": "string", "enum": list(item["marks"])}},
                             "required": ["mark"], "additionalProperties": False})
        state = {"proof": None, "first": None}

        def on_event(event, child):
            if event.get("type") == "system" and event.get("subtype") == "init":
                state["proof"] = proof_of_judge(event)
                if state["proof"]:
                    child.stop()
            elif event.get("type") == "assistant" and state["first"] is None:
                state["first"] = (event.get("message") or {}).get("usage") or {}

        started = time.monotonic()
        events, ended, scrubber, kept = self.run_child(self.flags(schema), judge_text(item), seconds, self.scrubber,
                                                       on_event)
        result = next((e for e in reversed(events) if e.get("type") == "result"), None)
        usage = mapped_usage(result, state["first"])
        answer = (result or {}).get("structured_output")
        given = answer.get("mark") if isinstance(answer, dict) else None
        given, hidden = scrubber.text(given) if isinstance(given, str) else (given, 0)
        self.last = {"usage": usage, "seconds": round(time.monotonic() - started, 3), "hidden": hidden}
        if state["proof"] or kept or not ended or result is None or result.get("subtype") != "success" \
                or result.get("is_error") or not isinstance(given, str):
            cause = state["proof"] or ("the command line kept files for the call" if kept else None) or \
                ("the call was over its time limit" if not ended else None) or "the judge gave no structured mark"
            raise RouteError(scrubber.text(cause)[0], usage)
        return given
