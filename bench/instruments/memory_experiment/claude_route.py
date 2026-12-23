"""The real route (R1 to R10): one ``claude -p`` session for each case and arm, the model given only the arm's tools
through the gate's tool server, and a tool-less ``claude -p`` call as the judge.

Each child gets an environment built from nothing (R4): PATH, the home folder (an argument, or the password
database), the locale, its own temp folder, the user, and the privacy switches; no variable of the surrounding process
whose name starts with ANTHROPIC_ or CLAUDE_. Its working folder is a new folder with a random name under the temp
folder (R9.2). The session's first message is required and must list the gate's tools and server and nothing else
(R3, R10.4); every abnormal end is a failure with its cause, never a reply (R10.5); the result event decides, never
the exit code (R9.6). A call outside the arm's list fails the session (R11.1), and every listed call in the stream
must have its one entry in the gate's log (R11.2). Nothing is replaced in any text (R10): the
login check is read only for the kind of login, the organisation's id and the plan; no address is read."""

import contextlib
import json
import math
import os
import pwd
import re
import secrets
import select
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from hashlib import sha256
from pathlib import Path
from time import CLOCK_REALTIME, clock_gettime
from types import SimpleNamespace

from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError

from .marks import Judge
from .meaning import LOAD_SECONDS, UNKNOWN, said, waited, without_vectors
from .reader import (INTERRUPTS, LEFT, LIMIT, OMITTED, POLL, MemoryPressure, SessionResult, SessionRoute, Stuck,
                     ProviderStop, RouteStop, check_spacing)
from .prompt import whole

MODEL = "claude-opus-5-5"  # of a route that names no other; it then runs with the command line's own effort
# The model and effort a route may name instead, always both. The effort is what the session was asked for: the
# command line's stream does not say which effort it ran with.
CHOICES = {"reader": (("claude-opus-5-6", "medium"), ("claude-sonnet-5-6", "low")),
           "judge": (("claude-sonnet-5-6", "low"), ("claude-opus-5-6", "medium"))}
VERSION = re.compile(r"\d{1,6}(?:\.\d{1,6}){1,3}(?: \([A-Za-z ]{1,40}\))?")  # what ``--version`` may say (recorded)
SERVER = "store"  # one server name for every arm (R2)
PREFIX = f"mcp__{SERVER}__"
SWITCHES = {"DISABLE_TELEMETRY": "1", "DISABLE_ERROR_REPORTING": "1",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "CLAUDE_CODE_SKIP_PROMPT_HISTORY": "1",
            # the pinned model only: no automatic fallback after a refusal or a model the account cannot use, no
            # fast mode (2.1.353, live: a refusal then ends the session on the pinned model)
            "CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK": "1", "CLAUDE_CODE_DISABLE_MODEL_ACCESS_FALLBACK": "1",
            "CLAUDE_CODE_DISABLE_FAST_MODE": "1"}
LOCALE = "en_US.UTF-8"
STOP_GRACE = (10.0, 5.0)  # after an interrupt, after a termination; then the child's group is killed
KILL_GRACE = 5.0
PERSISTED = "<persisted-output>"  # the command line's preview in place of a long tool answer (R9.5)
SYNTHETIC = "<synthetic>"  # the model the command line names on a message it makes itself (an error's), not a model's
GATE_STOPS = ("call limit", "room used up")  # the gate's own ends: in the pair, shown apart
REFUSED = "the model refused the request"  # a session's own cause: never a reply, a provider stop or a judging
BAD_STOPS = {"refusal": "a refusal", "max_tokens": "the output limit", "pause_turn": "a paused turn",
             "model_context_window_exceeded": "the context window's limit"}  # stop reasons that are no answer (R10.5)
OUTSIDE = "a call outside the list"
ANSWERED = "a tool answered in a set-up without tools"
# Every field of a stream's events that the route reads to decide an outcome, a cause, a count or a stop's details,
# by event type and key (a pair: a key inside an object), with its type; absent or null is allowed. ``field`` is the
# only reader, and refuses a pair not declared here; ``stream_fault`` checks them all (a wrong type: unsound).
WORD, NUM, COUNT, MAP = (str,), (int, float), (int,), (dict,)
TOKENS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")
FIELDS = {
    "*": {"type": WORD, "subtype": WORD},
    "result": {"is_error": (bool,), "api_error_status": NUM, "terminal_reason": WORD, "stop_reason": WORD,
               "result": WORD, "usage": MAP, **{("usage", key): COUNT for key in TOKENS}, "structured_output": MAP,
               ("structured_output", "mark"): WORD},
    "system": {"status": WORD, "attempt": COUNT, "error_status": NUM, "error": WORD, "usage_limit": MAP,
               ("usage_limit", "resets_at"): NUM},
    "assistant": {"error": WORD, "api_error_status": NUM, "message": MAP, ("message", "content"): (list,),
                  ("message", "model"): WORD,
                  ("message", "stop_reason"): WORD, ("message", "usage"): MAP,
                  **{("message", "usage", key): COUNT for key in TOKENS}},
    "rate_limit_event": {"rate_limit_info": MAP, ("rate_limit_info", "status"): WORD,
                         ("rate_limit_info", "resetsAt"): NUM},
}
CALL_ID = re.compile(r"[A-Za-z0-9_]{1,64}")  # a plain id of a call: letters, digits, underscore
KNOWN_EVENTS = ("system", "assistant", "user", "result", "stream_event", "rate_limit_event")
BUILTIN_AGENTS = {"claude", "Explore", "general-purpose", "Plan", "statusline-setup"}  # 2.1.348; no tool reaches them
LOGIN_KEYS = ("loggedIn", "authMethod", "orgId", "subscriptionType")  # all that is read of the login check (R10.1)
JUDGE_SYSTEM = ("You mark one reply to a question against the expected answer and, where given, the stale answer it "
                "replaced. Give exactly one of the marks offered, as the schema asks.")


def model_choice(kind, model=None, effort=None):
    """The model and effort of the ``kind`` of route: one of its pairs, or ``MODEL`` and no effort when neither is
    named. Anything else is refused, one of the two alone included."""
    if model is None and effort is None:
        return MODEL, None
    if (model, effort) not in CHOICES[kind]:
        raise RehearsalError(f"the {kind}'s model and effort are named together, from: "
                             + "; ".join(" ".join(pair) for pair in CHOICES[kind]))
    return model, effort


class RouteError(RuntimeError):
    """A failed session or judge call; ``usage`` holds what the provider reported."""

    def __init__(self, cause, usage=None):
        super().__init__(cause)
        self.usage = usage or {}


def password_home():
    return pwd.getpwuid(os.getuid()).pw_dir


DARWIN_USER_TEMP_DIR = 65537  # _CS_DARWIN_USER_TEMP_DIR of macOS <unistd.h>; Python 3.11 lacks the name, not the call


def system_temp():
    """The account's own temp folder on macOS (the per-user folder ``confstr`` names), never one a surrounding variable
    names (which may name the person or the project) and never the shared ``/tmp``. Where there is none (Linux), the
    route refuses: a folder under the run's own folder would put the run's path in every session's added text (R9.2);
    ``--claude-temp`` names a folder instead."""
    found = None
    if sys.platform == "darwin":
        for name in ("CS_DARWIN_USER_TEMP_DIR", DARWIN_USER_TEMP_DIR):
            try:
                found = os.confstr(name)
            except (ValueError, OSError, TypeError):
                continue
            if found:
                break
    if not (found and os.path.isdir(found) and os.path.realpath(found) not in SHARED_TEMP):
        raise RehearsalError("no per-user temp folder for claude-p's working folders; name one with --claude-temp")
    return found


SHARED_TEMP = ("/tmp", "/private/tmp")


def checked_temp(path, *, named):
    """The folder the working folders are made in, the default or one named with ``--claude-temp``: it exists, is a
    folder owned by this user, is not writable by group or others, and is not the shared temp folder. A failed check
    is refused, naming the condition and never the path. Returns the folder's real path."""
    which = "the folder named with --claude-temp" if named else "the account's own temp folder"
    try:
        info = os.stat(path)
    except (OSError, TypeError, ValueError):
        raise RehearsalError(f"{which} does not exist") from None
    if not stat.S_ISDIR(info.st_mode):
        raise RehearsalError(f"{which} is not a folder")
    if os.path.realpath(path) in SHARED_TEMP:
        raise RehearsalError(f"{which} is the shared temp folder")
    if info.st_uid != os.getuid():
        raise RehearsalError(f"{which} is not owned by this user")
    if info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise RehearsalError(f"{which} is writable by group or others")
    return Path(os.path.realpath(path))


def child_env(claude, tmp, home):
    """R4: built from nothing; the only CLAUDE_ names are the fixed switches, none comes from the parent."""
    user = pwd.getpwuid(os.getuid()).pw_name
    env = {"PATH": f"{os.path.dirname(os.path.abspath(claude))}:/usr/bin:/bin", "HOME": str(home),
           "LANG": LOCALE, "LC_ALL": LOCALE, "TMPDIR": str(tmp), "USER": user, "LOGNAME": user, **SWITCHES}
    if any(key.startswith(("ANTHROPIC_", "CLAUDE_")) and key not in SWITCHES for key in env):
        raise RehearsalError("the child's environment holds a variable it must not")
    return env


def private_write(path, text):
    """A new private file, mode 600 whatever the umask; a path that exists already is refused (R11.6)."""
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.fchmod(descriptor, 0o600)
    with open(descriptor, "wb" if isinstance(text, bytes) else "w",
              **({} if isinstance(text, bytes) else {"encoding": "utf-8"})) as stream:
        stream.write(text)


def _remove_empty(path):
    """A folder of the route, removed only when it is empty (never a tree); True when it is gone."""
    try:
        os.rmdir(path)
    except FileNotFoundError:
        pass
    except OSError:
        return False
    return True


def _remove_file(path):
    try:
        os.unlink(path)
    except OSError:
        pass


class Account:
    """R5, R10.1: the login the route runs under, checked before a run. Only the kind of login, the organisation's id
    and the plan are read; the run is bound to a hash of the last two, kept in the private state."""

    def __init__(self, claude, kind, version, identity, home, temp):
        self.claude, self.kind, self.version, self.identity = claude, kind, version, identity
        self.home, self.temp = str(Path(home).resolve()), str(Path(temp).resolve())
        self.program = None  # the program that passed the check (``program_of``): every session must run that one
        self.ended_at = None  # when the last session of any route under this login ended (the spacing's clock)

    def __repr__(self):
        return f"Account(kind={self.kind!r})"

    @classmethod
    def check(cls, claude, *, home=None, temp=None, left=None):
        home = Path(home or password_home()).resolve()
        temp = checked_temp(temp if temp is not None else system_temp(), named=temp is not None)
        if not claude or not os.path.isfile(claude) or not os.access(claude, os.X_OK):
            raise RehearsalError("the command line `claude` was not found")
        claude = os.path.abspath(claude)
        tmp = tempfile.mkdtemp(dir=temp)
        folder, entry, stuck = session_folder(tmp, home), secrets.token_hex(6), False
        before = [] if existed(folder) is False else [("session folder", folder)]  # or cannot tell: look only
        try:  # ``left``: the list of the checks' own folders (made before the run folder; README)
            if left is not None:
                note_left(left, entry, home, "pending", delete=[("working folder", tmp), *([] if before else [
                    ("session folder", folder)])], **({"look": before} if before else {}))
        except OSError:
            _remove_empty(tmp)
            raise RehearsalError("the list of the login check's folders could not be written") from None
        try:
            program = program_of(claude)  # before the checks, so that a change during them is seen at the first launch
            env = child_env(claude, tmp, home)
            status = _polled([claude, "auth", "status", "--json"], env, tmp)
            version = _polled([claude, "--version"], env, tmp).strip()
            found = login_fields(status)
            status = None  # the raw output is dropped at once, the four keys kept
        except Stuck:
            stuck = True  # a check's process group is not proven gone
            raise
        except (OSError, subprocess.SubprocessError):
            raise RehearsalError("the command line's login check failed") from None
        finally:  # clean only when no group was left unproven (Stuck): its folders gone, none there before
            if not stuck and _remove_empty(tmp) and existed(folder) is False and left is not None:
                with contextlib.suppress(OSError):  # else the entry stays pending
                    note_left(left, entry, home, "clean")
        if not isinstance(found, dict) or found.get("loggedIn") is not True or found.get("authMethod") != "claude.ai":
            raise RehearsalError("the command line is not signed in with a subscription login")
        org, plan = found.get("orgId"), found.get("subscriptionType")
        if not (isinstance(org, str) and org and isinstance(plan, str) and plan):
            raise RehearsalError("the login check names no organisation or no plan")
        if not VERSION.fullmatch(version):
            raise RehearsalError("the command line gives no version the record can hold")
        identity = sha256(f"memory-experiment login\0{org}\0{plan}".encode()).hexdigest()
        account = cls(claude, "claude.ai", version, identity, home, temp)
        account.program = program
        return account


def program_of(claude):
    """The program behind the command line's path (which may be a link that an update moves): its real path, its
    checksum, and the marks of the file by which a later look can skip reading it again."""
    path = os.path.realpath(claude)
    digest = sha256()
    with open(path, "rb") as stream:
        info = os.fstat(stream.fileno())
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return {"path": path, "sha256": digest.hexdigest(), "file": _file_marks(info)}


def _file_marks(info):
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def same_program(account):
    """Before each session: the program is still the one that passed the check, else the run stops ("program"). An
    update puts another file behind the same path, and with it other text around the prompt."""
    held = getattr(account, "program", None)
    if held is None:  # an account made without the check
        return
    try:
        if os.path.realpath(account.claude) == held["path"] and _file_marks(os.stat(held["path"])) == held["file"]:
            return
        found = program_of(account.claude)
    except OSError:
        raise RouteStop("program") from None
    if (found["path"], found["sha256"]) != (held["path"], held["sha256"]):
        raise RouteStop("program")
    held["file"] = found["file"]  # touched, not changed


def _polled(args, env, cwd, seconds=60):
    """A set-up check's output. Its wait polls the count: one counted before starts nothing, one during (or its time
    limit) ends it. On every way out its own process group is killed and proven gone, as a session's child's is (a
    descendant may outlive a leader that ended by itself), else ``Stuck``. The output is read to its end without
    reaping the leader, so the group is signalled only while its id is surely the check's own (the unreaped leader
    holds it; the launch made it a new session); after the reap the group is only probed (signal 0). Its output is
    taken once it has ended AND the leader has exited (seen without reaping it), as ``communicate`` took it: a check
    that closes its output and keeps running has not finished, and times out at its limit."""
    if not INTERRUPTS.pending():
        with contextlib.nullcontext(subprocess.Popen(args, env=env, cwd=cwd, stdout=subprocess.PIPE,
                                                     stderr=subprocess.DEVNULL, start_new_session=True)) as proc:
            chunks, left, until, ended, gone, exited = [], math.ceil(seconds / POLL), time.monotonic() + seconds, \
                False, False, None
            try:  # only a wait that came back empty spends a slice; the clock bounds a check that keeps writing
                exited, gone = _exit_watch(proc.pid)  # it never reaps the leader
                while left and not INTERRUPTS.pending() and time.monotonic() < until:
                    ready = select.select(([] if ended else [proc.stdout]) + ([] if gone or exited is None else
                                                                              [exited]), [], [],
                                          min(POLL, max(0.0, until - time.monotonic())))[0]  # capped by the time left
                    left -= not ready
                    if proc.stdout in ready:
                        chunk = os.read(proc.stdout.fileno(), 65536)
                        ended = not chunk
                        chunks.append(chunk)
                    gone = gone or exited in ready or (exited is None and os.waitid(
                        os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None)
                    if ended and gone and time.monotonic() <= until:  # at its end, its leader exited (not reaped)
                        return b"".join(chunks).decode("utf-8", "replace")
            finally:
                if exited is not None:
                    exited.close()
                proc.stdout.close()  # by hand: Popen's own exit (not used) waits without a bound
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):  # macOS: a group left with zombies (its leader) only
                    pass
                except OSError as error:
                    raise Stuck("a set-up check's process group is not proven gone") from error
                try:
                    proc.wait(KILL_GRACE)
                except Exception as error:  # a leader that cannot be reaped: not proven gone
                    raise Stuck("a set-up check's process group is not proven gone") from error
                if not Child.group_gone(SimpleNamespace(proc=proc), time.monotonic() + KILL_GRACE):
                    raise Stuck("a set-up check's process group is not proven gone")
    if INTERRUPTS.pending():
        INTERRUPTS.end()
    raise subprocess.TimeoutExpired(args, seconds)


def _exit_watch(pid):
    """(readable for ``select`` once ``pid`` has exited, or None; True if it has already), never reaping it: a pidfd,
    a kqueue ("no such process" at its registration is an exit: a zombie), else ``waitid`` asked at each slice."""
    if hasattr(os, "pidfd_open"):
        return open(os.pidfd_open(pid), "rb", buffering=0), False
    if hasattr(select, "kqueue"):
        queue = select.kqueue()
        try:
            queue.control([select.kevent(pid, select.KQ_FILTER_PROC, select.KQ_EV_ADD, select.KQ_NOTE_EXIT)], 0, 0)
        except BaseException as error:  # closed on every way out
            queue.close()
            if isinstance(error, ProcessLookupError):
                return None, True
            raise
        return queue, False
    if hasattr(os, "waitid") and hasattr(os, "WNOWAIT"):
        return None, False
    raise RehearsalError("this system offers no way to see a set-up check's end without reaping it")


def login_fields(text):
    """The login check's four keys; every other field is dropped as it is parsed (R10.1)."""
    try:
        found = json.loads(text, object_pairs_hook=lambda pairs: {k: v for k, v in pairs if k in LOGIN_KEYS})
    except ValueError:
        return None
    return found if isinstance(found, dict) else None


def session_folder(cwd, home):
    """The command line's own session folder for a working folder (names are counted there, no file is opened)."""
    return Path(home) / ".claude" / "projects" / re.sub(r"[^A-Za-z0-9]", "-", os.path.realpath(cwd))


def count_files(folder):
    """The files under ``folder`` (none when it does not exist). A folder that cannot be read or walked raises
    OSError: an inspection that could not look is never "empty"."""
    try:
        if not stat.S_ISDIR(os.stat(folder).st_mode):
            return 0
    except (FileNotFoundError, NotADirectoryError):
        return 0

    def failed(error):
        raise error

    return sum(len(files) for _, _, files in os.walk(folder, onerror=failed))


UNINSPECTED = -1  # the count of a session whose folders could not be inspected: a failure, as kept files are


def kept_cause(kept, what):
    if kept == UNINSPECTED:
        return "the command line's folders could not be inspected"
    return f"the command line kept {kept} files for the {what}" if kept else None


def existed(place):
    """True or False as seen; None when the look failed (say, an inaccessible parent): listed only to look at."""
    try:
        os.lstat(place)
        return True
    except FileNotFoundError:
        return False
    except OSError:
        return None


class Unresolved(str):
    """A location that cannot be resolved (a NUL in it, a chain of links too long): never clean."""


def memory_folder(init, folder, cwd):
    """The memory folder a first message names, when it lies outside the session folder (else None); both real paths,
    a relative one from the working folder; one that cannot be resolved is returned as named (``Unresolved``)."""
    paths = init.get("memory_paths") if isinstance(init, dict) else None
    auto = paths.get("auto") if isinstance(paths, dict) else None
    try:
        place = os.path.realpath(os.path.join(cwd, auto)) if isinstance(auto, str) and auto else None
    except (ValueError, RecursionError):
        return Unresolved(auto)
    return place if place and not Path(place).is_relative_to(os.path.realpath(folder)) else None


def note_left(path, entry, home, state=None, **places):
    """One line of the private list of where the command line may leave files (README, "After a reading"), for
    the session ``entry``: ``delete``, the folders this run made for it, written "pending" before its launch;
    ``look``, folders that existed before (look, do not delete), each with the files it held when listed and the
    launch's second (``files``, ``since``) once known; "clean" once it ended with none left. A location under the
    command line's home is written relative to it. Appended to, mode 600; nothing is deleted here."""
    def where(place):
        place, under = Path(place), Path(place).is_relative_to(home)
        return {("home_relative" if under else "path"): str(place.relative_to(home) if under else place)}

    line = {"entry": entry, **({"state": state} if state else {}),
            **{key: [{"location": what, **where(place), **dict(*extra)} for what, place, *extra in found]
               for key, found in places.items()}}
    descriptor = os.open(path, os.O_CREAT | os.O_APPEND | os.O_RDWR, 0o600)
    try:  # a line a failed append cut short (a full disk) is ended first, so it never joins this one
        os.fchmod(descriptor, 0o600)
        size = os.fstat(descriptor).st_size
        tail = b"\n" if size and os.pread(descriptor, 1, size - 1) != b"\n" else b""
        data = tail + (json.dumps(line) + "\n").encode("utf-8")
        if os.write(descriptor, data) != len(data):
            raise OSError("the list was written in part")
    finally:
        os.close(descriptor)


def _content_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if isinstance(block, dict))
    return ""


def read_event(line):
    """One line of the stream as an event, or None when it is not a JSON object."""
    try:
        event = json.loads(line)
    except ValueError:
        return None
    return event if isinstance(event, dict) else None


def cleanup_budget():
    return sum(STOP_GRACE) + KILL_GRACE + 1.0


class Child:
    """One ``claude -p`` process. It is started and recorded before anything is written to it; its input is written
    by a thread, so that a child that does not read is still stopped at its limit. Its stream is read as bytes as it
    comes: a line that is not UTF-8 or not JSON is counted, and a crash of the reading thread is recorded (R10.5). It
    is stopped by interrupt, termination and kill (R6.4)."""

    def __init__(self, command, env, cwd):
        self.cwd = cwd  # the working folder made for this session (R11.4)
        self.events, self.errors, self.stopping = [], [], threading.Event()
        self.stopped = threading.Event()
        self.stop_lock = threading.Lock()
        self.stop_started = self.events_at_stop = None  # what came after the harness's stop is not the session's
        self.raw, self.stopper = [], None
        self.artifact_error = self.undelivered = False  # undelivered: the prompt was not written whole (no stop)
        self.bad_lines = self.bad_bytes = 0
        self.failed = None  # the route's own handler failed on an event (its type name)
        self.timed_out = self.cancelled = False  # step 1: decided at the limit, whatever arrives after it
        self.crashed = None  # the thread that reads the stream failed (its type name)
        self.unread = False  # the model's stream (stdout) was not read to its end (its reading failed or never ended)
        self.threads = []  # cleanup is valid before the stream readers have started
        self.proc = subprocess.Popen(command, env=env, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, start_new_session=True)

    def start(self, stdin_text, on_event):
        def write():  # in pieces that never block, each under the stop's lock: none after a stop is decided
            try:
                data, pipe = stdin_text.encode("utf-8"), self.proc.stdin.fileno()
                os.set_blocking(pipe, False)
                while data:
                    with self.stop_lock:
                        if self.stopping.is_set():
                            break
                        with contextlib.suppress(BlockingIOError):
                            data = data[os.write(pipe, data[:65536]):]
                    select.select([], [pipe], [], POLL)
            except (BrokenPipeError, OSError, ValueError):  # the child closed its input, or a write failed
                with self.stop_lock:  # a stop decided before stays the session's cause
                    self.undelivered = not self.stopping.is_set()
            except AttributeError:  # no pipe (a stand-in)
                pass
            finally:
                with contextlib.suppress(OSError, ValueError):
                    self.proc.stdin.close()

        def read():
            try:
                for raw in self.proc.stdout:
                    self.raw.append(raw)
                    if not raw.strip():
                        continue
                    try:
                        line = raw.decode("utf-8")
                    except UnicodeDecodeError:
                        self.bad_bytes += 1
                        continue
                    event = read_event(line)
                    if event is None:
                        self.bad_lines += 1
                        continue
                    with self.stop_lock:  # wholly before or after the stop's cut (``events_at_stop``)
                        self.events.append(event)
                    try:
                        on_event(event, self)
                    except Exception as error:  # noqa: BLE001 - a broken handler stops the session
                        self.failed = self.failed or type(error).__name__
                        self.stop()
            except BaseException as error:  # noqa: BLE001 - the session is a failure, never a reply
                self.crashed, self.unread = type(error).__name__, True
                self.stop()

        def drain():
            size = 0
            for line in self.proc.stderr:
                if size < 64_000:
                    self.errors.append(line.decode("utf-8", "replace"))
                    size += len(line)

        self.threads = [threading.Thread(target=f, daemon=True) for f in (read, drain, write)]
        for thread in self.threads:
            thread.start()

    def stop(self):
        """Interrupt, then terminate, then kill the group; nothing of a stopped session is counted as a reply."""
        with self.stop_lock:
            if self.stopper is not None and self.stopper.ident is not None:
                return
            if self.stop_started is None:
                self.stop_started, self.events_at_stop = time.monotonic(), len(self.events)
            self.stopping.set()
            self.stopper = threading.Thread(target=self._stop, daemon=True)
            self.stopper.start()

    def _stop(self):
        try:
            self._stop_group()
        finally:
            self.stopped.set()

    def _stop_group(self):
        for sig, wait in ((signal.SIGINT, STOP_GRACE[0]), (signal.SIGTERM, STOP_GRACE[1]), (signal.SIGKILL, KILL_GRACE)):
            try:
                self.proc.poll()  # reap the leader before testing the group's lifetime
                os.killpg(self.proc.pid, 0)
                if sig == signal.SIGINT and self.proc.returncode is None:
                    self.proc.send_signal(sig)
                else:
                    os.killpg(self.proc.pid, sig)
            except (ProcessLookupError, PermissionError):
                return
            if sig == signal.SIGKILL:
                return
            deadline = time.monotonic() + wait
            while time.monotonic() < deadline:
                self.proc.poll()
                try:
                    os.killpg(self.proc.pid, 0)
                except (ProcessLookupError, PermissionError):
                    return
                time.sleep(0.02)

    def kill(self):
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError as error:  # "not permitted" or any other answer: the group is not proven gone
            raise Stuck("the process group is not proven gone") from error
        try:
            self.proc.wait(KILL_GRACE)
        except Exception as error:  # a leader that cannot be reaped, or any other error: not proven gone
            raise Stuck("the process group is not proven gone") from error

    def group_gone(self, until):
        """True once the group id answers "no such process" (checked until ``until``, monotonic): its end proven."""
        for _ in range(max(1, int((until - time.monotonic()) / 0.02) + 1)):  # a count of checks, not a clock loop
            try:
                os.killpg(self.proc.pid, 0)
            except ProcessLookupError:
                return True
            except PermissionError:  # macOS answers so for a group of zombies: not yet proven, check again
                pass
            except OSError as error:
                raise Stuck("the process group is not proven gone") from error
            time.sleep(0.02)
        return False

    def _leader(self, deadline):
        """True when the leader exited by ``deadline``; False at it, or (main thread) on a counted interrupt."""
        left = max(0.0, deadline - time.monotonic())
        main = threading.current_thread() is threading.main_thread()
        for _ in range(max(1, math.ceil(left / POLL)) if main else 1):  # a count of slices, not a clock loop
            try:
                self.proc.wait(min(POLL, left) if main else left)
                return True
            except subprocess.TimeoutExpired:
                left = max(0.0, left - POLL)
                if INTERRUPTS.pending():
                    return False
        return False

    def wait(self, deadline):
        """Wait until ``deadline`` (monotonic); True when the child ended by itself in time. It returns only when
        the whole process group is proven gone, else ``Stuck``: the leader's end is not the group's. On the main
        thread it polls; a counted interrupt starts the stop sequence here, and the cleanup below proves the group."""
        if self._leader(deadline):
            self.timed_out = self.timed_out or (time.monotonic() > deadline and
                                               (self.stop_started is None or self.stop_started > deadline))
            ended = not self.stopping.is_set() and not self.timed_out
            if self.timed_out:
                self.stop()
        elif INTERRUPTS.pending():
            self.stop()
            ended = False
        else:
            self.timed_out = self.timed_out or self.stop_started is None or self.stop_started > deadline
            self.stop()
            ended = False
        cleanup = time.monotonic() + cleanup_budget()
        try:
            self.proc.wait(max(0.0, cleanup - time.monotonic()))
        except subprocess.TimeoutExpired:
            self.kill()
            raise Stuck("the child did not exit within the cleanup budget") from None
        if not self.group_gone(time.monotonic() + 0.2):  # members that outlive the leader get the stop sequence
            self.stop()
        for thread in self.threads[:2]:
            if thread.ident is not None:  # a reader made and never started (an interrupted start) is not joined
                thread.join(min(10, max(0.0, cleanup - time.monotonic())))
        if any(thread.ident is None or thread.is_alive() for thread in self.threads[:2]):
            self.crashed = self.crashed or "IncompleteDrain"
            self.unread = self.unread or self.threads[0].ident is None or self.threads[0].is_alive()  # stdout's
            self.stop()
        if self.stopper is not None and not self.stopped.wait(max(0.0, cleanup - time.monotonic())):
            self.kill()
            raise Stuck("the process group did not finish cleanup")
        if not self.group_gone(cleanup):
            self.kill()
            if not self.group_gone(time.monotonic() + KILL_GRACE):
                raise Stuck("the process group is not proven gone")
        if len(self.threads) > 2 and self.threads[2].ident is not None:  # with the group gone, its next write ends it
            self.threads[2].join(1.0)
            with self.stop_lock:
                self.undelivered = self.undelivered or (self.threads[2].is_alive() and not self.stopping.is_set())
        return ended


def mapped_usage(result, first):
    """R8: the provider's usage as the harness counts it. Input that was not read from the cache, cache reads apart,
    output; the first request's whole input beside the harness's count of the prompt. A result without usage, or with
    none on an error, is "usage unknown"."""
    usage = field(result, "usage", "result") or {}
    malformed = any("usage" in (key, key[0]) for key in mistyped(result)) or \
        (first is not None and not isinstance(first, dict))  # the first request's usage: the route's own read
    numbers = {key: field(result, ("usage", key), "result") or 0 for key in TOKENS}
    found = {"input_tokens": numbers["input_tokens"] + numbers["cache_creation_input_tokens"],
             "cached_tokens": numbers["cache_read_input_tokens"], "output_tokens": numbers["output_tokens"],
             "retries": 0, "sessions": 1}
    first = first if isinstance(first, dict) else {}
    found["provider_prompt_tokens"] = sum(first.get(key) if type(first.get(key)) is int else 0 for key in (
        "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    found["usage_unknown"] = int(not usage or not any(numbers.values()))
    found["usage_malformed"] = int(malformed)
    return found


def _names(value):
    """Agents or plugins in either shape the command line may send: names, or objects that carry a name."""
    if not isinstance(value, list):
        return None
    found = []
    for item in value:
        if isinstance(item, str):
            found.append(item)
        elif isinstance(item, dict) and isinstance(item.get("name"), str):
            found.append(item["name"])
        else:
            return None
    return found


def _builtin_plugin(item):
    if isinstance(item, str):
        return item.endswith("@builtin")
    return isinstance(item, dict) and item.get("path", "builtin") == "builtin" and \
        str(item.get("source", "")).endswith("@builtin") and set(item) <= {"name", "path", "source"}


def _empty_memory(value, cwd=None):
    """The memory folder the command line names holds no file (that folder only, never its parent); one that
    cannot be read is not empty."""
    try:
        return isinstance(value, dict) and set(value) <= {"auto"} and all(
            isinstance(path, str) and not count_files(Path(os.path.realpath(os.path.join(cwd or "", path))))
            for path in value.values())  # resolved as ``memory_folder`` resolves it
    except (OSError, ValueError, RecursionError):  # a path that cannot be resolved or looked at (a NUL in it)
        return False


def _text(value):
    return isinstance(value, str)


def _flag(value):
    return isinstance(value, bool)


# R10.4: every field of the first message the route knows, with what it must hold. A field not listed refuses the
# session; the first seven must be there. ``tools``, ``mcp_servers`` and ``model`` are checked against the session's own.
INIT_FIELDS = {
    "type": lambda v: v == "system", "subtype": lambda v: v == "init", "tools": None, "mcp_servers": None,
    "model": None, "permissionMode": lambda v: v == "dontAsk", "apiKeySource": lambda v: v == "none",
    "skills": lambda v: v == [], "slash_commands": lambda v: v == [], "additional_directories": lambda v: v == [],
    "agents": lambda v: _names(v) is not None and set(_names(v)) <= BUILTIN_AGENTS,
    "plugins": lambda v: isinstance(v, list) and all(_builtin_plugin(item) for item in v),
    "memory_paths": None, "output_style": lambda v: v == "default",
    "analytics_disabled": lambda v: v is True, "product_feedback_disabled": lambda v: v is True,
    "sandbox_enabled": _flag, "served_by_anthropic": lambda v: v is True, "per_turn_effort_active": _flag,
    "ultrathink_available": _flag, "ultrathink_typed_raises": _flag,
    "capabilities": lambda v: isinstance(v, list) and all(isinstance(item, str) for item in v),
    "claude_code_version": _text, "cwd": _text, "original_cwd": _text, "session_id": _text, "uuid": _text,
    "written_at": _text, "messaging_socket_path": _text, "fast_mode_state": _text,
    "fast_mode_disabled_reason": _text, "view_mode": _text,
}
REQUIRED = ("type", "subtype", "tools", "mcp_servers", "model", "permissionMode", "apiKeySource", "cwd")
# The word of a route stop for each field of the first message (``reader.ROUTE_WORDS``), the first that failed in
# this order; any other field is "settings", a field unknown or missing "fields".
CHECKS = {"served_by_anthropic": "provider", "model": "model", "apiKeySource": "key source",
          "permissionMode": "permission", "tools": "tools", "mcp_servers": "servers", "cwd": "working folder",
          "original_cwd": "working folder", "memory_paths": "memory folder"}


class Refusal(str):
    """A failed proof of a first message that came: its cause (field names, never values) and its route word."""

    def __new__(cls, text, word):
        made = super().__new__(cls, text)
        made.word = word
        return made


def _field(name):
    return name if re.fullmatch(r"[A-Za-z0-9_]{1,64}", str(name)) else "a field with an unusual name"


def _same_folder(reported, cwd):  # a reported folder that cannot be resolved (a NUL in it) is not the session's
    try:
        return isinstance(reported, str) and os.path.realpath(reported) == os.path.realpath(cwd)
    except ValueError:
        return False


def proof(init, *, tools, servers, cwd=None, model=MODEL):
    """R3, R10.4: the first message holds only fields the route knows, each as it must be: exactly ``tools`` and
    ``servers`` (name, status), and nothing a session could use besides (no skill, command, extra folder or output
    style; built-in plugins and agents only, no tool reaches an agent; no key source; the session's ``model`` and the
    permission mode as set; an empty memory folder), and the working folder made for this session, ``cwd`` (R11.4, compared
    after resolving links on both sides). Returns the cause, naming fields and never their values, or None."""
    if not isinstance(init, dict):
        return "the session gave no first message"
    unknown = sorted(_field(key) for key in init if key not in INIT_FIELDS)
    if unknown:
        return Refusal(f"the first message has fields the route does not know ({', '.join(unknown)})", "fields")
    missing = [key for key in REQUIRED if key not in init]
    if missing:
        return Refusal(f"the first message lacks fields ({', '.join(missing)})", "fields")
    listed = init["mcp_servers"]
    listed = [(item.get("name"), item.get("status")) if isinstance(item, dict) else item
              for item in listed] if isinstance(listed, list) else None
    bad = [key for key, check in INIT_FIELDS.items() if key in init and check is not None and not check(init[key])]
    bad += ["model"] if init["model"] != model else []
    bad += ["memory_paths"] if "memory_paths" in init and not _empty_memory(init["memory_paths"], cwd) else []
    if not (isinstance(init["tools"], list) and sorted(map(str, init["tools"])) == sorted(tools)):
        bad.append("tools")
    if listed != servers:
        bad.append("mcp_servers")
    for key in ("cwd", "original_cwd"):  # R11.4: the session's own folder, where the first message names one
        if cwd is not None and key in init and not _same_folder(init[key], cwd):
            bad.append(key)
    word = next((CHECKS[key] for key in CHECKS if key in bad), "settings")
    return Refusal(f"the first message holds what it may not ({', '.join(sorted(bad))})", word) if bad else None


def other_model(event, asked=MODEL):
    """An assistant message that names a model other than ``asked``, the session's own, or the command line's own marker on a
    message that carries no error (the marker is allowed only on an error message the command line wrote itself); or
    a sign that the command line moved the session by itself: its `model_refusal_fallback` event or a content block of
    type `fallback`, even with no other model's message."""
    content = _raw(event, ("message", "content"))
    if _raw(event, "subtype") == "model_refusal_fallback" or isinstance(content, list) and any(
            isinstance(block, dict) and block.get("type") == "fallback" for block in content):
        return True
    model = _raw(event, ("message", "model")) if _raw(event, "type") == "assistant" else None  # any type
    return model is not None and model != asked and not (model == SYNTHETIC and _assistant_error(event))


def model_of(child):
    """The model the session was asked to run on (``run_child`` sets it before the stream is read)."""
    return getattr(child, "model", MODEL)


def route_stop(state, child, usage, account):
    """The run's stop when a session did not prove the approved route: a first message that came and failed its
    proof, or a message of another model; or a model's stream that gave events and was not read to its end (its
    reading failed or did not end), so that a proof may be unread or unfinished ("fields": not all proved).
    ``child`` is None when the session's end could not be read. The session's usage goes with it, and the
    "unknown" streak starts again."""
    word = "model" if state.get("other") or child is not None and any(
        other_model(e, model_of(child)) for e in child.events) else \
        getattr(state["proof"], "word", None) or \
        ("fields" if state["seen"] and getattr(child, "unread", False) else None)
    if word:
        stop, account.unknown_in_a_row = RouteStop(word), 0
        stop.usage = usage
        raise stop


def kind_of(event):
    """An event's kind for a cause: its type and subtype when they are plain words, never other values."""
    kind = event.get("type") if event.get("type") in KNOWN_EVENTS else "an unknown"
    sub = event.get("subtype")
    return f"{kind}/{sub}" if isinstance(sub, str) and re.fullmatch(r"[a-z_]{1,40}", sub) else kind


def first_message(state, event, child, *, tools, servers):
    """R10.4: the first event of the stream must be the first message, and the only one. True when ``event`` is
    handled here (the first message, or anything that refuses the session). Every first message is proved, whatever
    its place; the first failed proof with a route word is kept over a stream out of order. An event before the
    first message does not stop the child: the stream is read on until a first message comes (then proved) or the
    session ends by itself or at its limit."""
    state["seen"] += 1
    is_init = event.get("type") == "system" and event.get("subtype") == "init"
    state["inits"] = state.get("inits", 0) + is_init
    checked = proof(event, tools=tools, servers=servers, cwd=child.cwd, model=model_of(child)) if is_init else None
    if getattr(checked, "word", None) and not getattr(state["proof"], "word", None):
        state["proof"] = checked  # the run's stop (``route_stop``), whatever else is wrong with the stream
    elif state["seen"] == 1:
        state["proof"] = checked if is_init else f"an event came before the first message ({kind_of(event)})"
    elif is_init:
        state["proof"] = state["proof"] or "the stream gave a second first message"
    state["other"] = state.get("other") or other_model(event, model_of(child))  # kept: a stop after a failed end needs it
    if getattr(state["proof"], "word", None) or state["other"] or state["proof"] and state["inits"]:
        child.stop()  # a failed proof or another model stops the run after the session (``route_stop``)
        return True
    return is_init or bool(state["proof"])  # an event before the first message: recorded, nothing more


# The one table of what ends a session (II). A PROVIDER cause stops the run and the case is done again; a SESSION
# cause is the session's own failure, recorded and never done again; an error result that names neither is UNKNOWN.
CAUSES = {
    "provider": {"status": {401, 403, 429, *range(500, 600)}, "terminal": {"api_error"},
                 "error": {"rate_limit", "overloaded", "authentication_failed", "billing_error", "server_error",
                           "oauth_org_not_allowed", "account_on_hold", "cloud_credential_error"}},
    "session": {"status": {400, 404, 413, 422}, "terminal": {"prompt_too_long"},
                "error": {"max_output_tokens", "invalid_request", "model_not_found"},
                "stop": set(BAD_STOPS), "subtype": {"error_max_turns"}},  # a refusal or a limit of its own
}
PROVIDER_ERRORS = (*sorted(CAUSES["provider"]["error"]), "unknown")  # the words a stop may record
UNKNOWN_IN_A_ROW = 3


def retries(child):
    return max((field(e, "attempt", "system") or 0 for e in child.events if field(e, "type") == "system" and
                field(e, "subtype") == "api_retry"), default=0)


def _raw(event, key):
    for part in key if isinstance(key, tuple) else (key,):
        event = event.get(part) if isinstance(event, dict) else None
    return event


def _declared(event):
    kind = _raw(event, "type")
    return {**FIELDS["*"], **FIELDS.get(kind, {})} if isinstance(kind, str) else FIELDS["*"]


def field(event, key, kind="*"):
    """The value of ``key`` on an event of type ``kind``; None when absent, null, of a wrong type (unsound) or on an
    event of another type. A pair the table does not declare is refused, whatever the event: a mistake, never None."""
    kinds = {**FIELDS["*"], **FIELDS.get(kind, {})}.get(key) if kind in FIELDS else None
    if kinds is None:
        raise LookupError(f"the route reads an undeclared field ({kind}, {key})")
    value = _raw(event, key) if kind == "*" or _raw(event, "type") == kind else None
    return value if _typed(value, kinds) else None


def _typed(value, kinds):  # a number must also be finite: 1e309 reads as infinity
    return type(value) in kinds and not (type(value) is float and not math.isfinite(value))


def mistyped(event):  # the declared fields of ``event`` whose value is of a wrong type; a tool result's flag too
    blocks = _raw(event, ("message", "content")) if _raw(event, "type") == "user" else None
    flags = [block.get("is_error") for block in (blocks if isinstance(blocks, list) else [])
             if isinstance(block, dict) and block.get("type") == "tool_result" and "is_error" in block]
    return [key for key, kinds in _declared(event).items() if not (_raw(event, key) is None or
                                                                   _typed(_raw(event, key), kinds))] + \
        [("message", "content", "is_error")] * any(type(flag) is not bool for flag in flags)  # a null too


def _named(status=None, error=None, terminal=None, stop=None, subtype=None):
    """The table's kind for one piece of evidence; ``api_error`` names the provider only when nothing else is named.
    A field of an unexpected type (a status that is not a number, a word that is not a string) names nothing."""
    status = status if type(status) in (int, float) else None
    error, terminal, stop, subtype = (v if isinstance(v, str) else None for v in (error, terminal, stop, subtype))
    for kind in ("session", "provider"):
        table = CAUSES[kind]
        if status in table["status"] or error in table["error"] or (terminal in table["terminal"] and
                                                                     terminal != "api_error") or \
                stop in table.get("stop", ()) or subtype in table.get("subtype", ()):
            return kind
    return None


def _evidence(event):
    """(status, word, None, stop reason) of a retry or an assistant error, each read under its own kind's key."""
    return (field(event, "error_status", "system") or field(event, "api_error_status", "assistant"),
            field(event, "error", "system") or field(event, "error", "assistant"), None,
            field(event, ("message", "stop_reason"), "assistant"))


def _assistant_error(event):
    """An assistant error: one with an error word, or with a status and no word."""
    return bool(field(event, "error", "assistant")) or field(event, "api_error_status", "assistant") is not None


def classify(child):
    """(kind, details): "provider", "session", "unknown" or None (no error evidence). Only evidence AFTER the
    model's last output counts besides the result: a failure the command line recovered from says nothing. With a
    result that reports an error (a failed subtype, ``is_error``, any status, ``api_error``, a session cause): one named
    by the result or that evidence (status, word, terminal reason, a stop reason that is no answer, its own turn
    limit) is the session's; else a provider cause named, or a retry or a rejected rate-limit event there (the
    no-response shape: retries without a status), is the provider's; else a failed subtype is the session's and the
    rest is "unknown". With no result, the last such evidence decides: a retry or a rejected rate-limit event
    (unless it names a session cause) or an assistant message with a provider word is the provider's. Events after
    the harness began to stop the child (the result its interrupt draws, for one) are not the session's evidence.
    A field of an unexpected type is never an exception."""
    stop = getattr(child, "events_at_stop", None)
    events = [e for e in (child.events if stop is None else child.events[:stop]) if isinstance(e, dict)]
    result = next((e for e in reversed(events) if field(e, "type") == "result"), None)
    output = max((i for i, e in enumerate(events) if field(e, "type") == "assistant" and
                  not _assistant_error(e) and field(e, ("message", "content"), "assistant")), default=-1)
    if output >= 0 and _named(stop=field(events[output], ("message", "stop_reason"), "assistant")) == "session":
        return "session", {}  # the last output decides first: a refusal or a limit of its own
    after = events[output + 1:]
    retry = [e for e in after if field(e, "type") == "system" and field(e, "subtype") == "api_retry"]
    rejected = [e for e in after if field(e, "type") == "rate_limit_event" and
                field(e, ("rate_limit_info", "status"), "rate_limit_event") == "rejected"]
    errors = [e for e in after if _assistant_error(e)]
    if result is not None:
        status, terminal, subtype = (field(result, "api_error_status", "result"),
                                     field(result, "terminal_reason", "result"), field(result, "subtype"))
        named = [_named(status, None, terminal, field(result, "stop_reason", "result"), subtype),
                 *[_named(*_evidence(e)) for e in reversed(after) if e in retry or e in errors]]
        if not (field(result, "is_error", "result") is True or status is not None or terminal == "api_error" or
                subtype != "success" or "session" in named):
            return None, {}
        kind = "session" if "session" in named else \
            "provider" if "provider" in named or retry or rejected or terminal == "api_error" else \
            "session" if subtype != "success" else "unknown"
    else:
        tail = [e for e in after if e in retry or e in rejected or e in errors]
        if not tail:
            return None, {}
        last = tail[-1]
        named = _named(*_evidence(last))  # its stop reason too, as with a result
        kind = "session" if any(_named(*_evidence(e)) == "session" for e in tail) else \
            named if field(last, "type") == "assistant" else "provider"  # a session cause wins, as with a result
        if kind is None:
            return None, {}
    details = {}
    for e in after:  # like the kind: nothing from before the model's last output
        status, error = field(e, "api_error_status", "result") or _evidence(e)[0], _evidence(e)[1]
        if status is not None:
            details["status"] = status
        if error in PROVIDER_ERRORS:
            details["error"] = error
        reset = field(e, ("usage_limit", "resets_at"), "system") or \
            field(e, ("rate_limit_info", "resetsAt"), "rate_limit_event")
        if reset is not None:
            details["reset"] = reset
    return kind, details


def provider_failure(child):
    """The stop for a named provider cause; None for anything else."""
    kind, details = classify(child)
    return ProviderStop(details) if kind == "provider" else None


def _compacting(event):
    return field(event, "type") == "system" and field(event, "subtype") != "api_retry" and any(
        "compact" in str(value or "").lower() for value in (field(event, "subtype"), field(event, "status", "system")))


def _hook(event):
    return field(event, "subtype") != "api_retry" and any("hook" in str(value or "").lower()
                                                           for value in (field(event, "type"), field(event, "subtype")))


def stream_fault(child):
    """Step 2 of the order: a stream that is not sound, with its cause; None for a sound one."""
    events = child.events
    if child.crashed:
        return f"the thread that reads the stream failed ({child.crashed})"
    if child.failed:
        return f"the route failed on an event of the stream ({child.failed})"
    if child.artifact_error:
        return "the private stream could not be written"
    if child.undelivered:  # what the model then gave answers a part of the prompt
        return "prompt not delivered"
    if child.bad_bytes:
        return f"{child.bad_bytes} lines of the stream are not UTF-8"
    if child.bad_lines:
        return f"{child.bad_lines} lines of the stream could not be read"
    if any(_compacting(e) for e in events):
        return "the command line compacted the session"
    if any(_hook(e) for e in events):
        return "a hook ran in the session"
    if any(other_model(e, model_of(child)) for e in events):
        return "a message came from another model"
    results = [e for e in events if field(e, "type") == "result"]
    if len(results) > 1:
        return f"the session gave {len(results)} results"
    if any(mistyped(e) for e in events):  # every field the route reads, of every event
        return "an event has a field of the wrong type"
    return None


def refused(child):
    """1 when the stream holds the model's refusal, whatever ended the session (a stream cut before its result
    included): a stop reason "refusal" on the result or on a message (the command line's own refusal message
    included), or its ``model_refusal_no_fallback`` event; 0 otherwise. A session counts once, whatever it holds."""
    return int(any(field(e, "stop_reason", "result") == "refusal" if field(e, "type") == "result" else
                   field(e, ("message", "stop_reason"), "assistant") == "refusal" if field(e, "type") == "assistant"
                   else field(e, "subtype") == "model_refusal_no_fallback" for e in child.events))


def end_fault(child, ends=("end_turn",)):
    """Step 6 of the order (R11.3): only a stop reason in ``ends`` is a clean end (the ordinary end of a turn for the
    reader, the structured-output call for the judge); returns the cause of any other end, or None."""
    events = child.events
    results = [e for e in events if field(e, "type") == "result"]
    if not results:
        return "the session gave no result"
    result = results[0]
    stops = [field(result, "stop_reason", "result")] + [field(e, ("message", "stop_reason"), "assistant")
                                                        for e in events]
    bad = next((stop for stop in stops if stop in BAD_STOPS), None)
    if bad:
        return REFUSED if bad == "refusal" else f"the session stopped with {BAD_STOPS[bad]}"
    if field(result, "stop_reason", "result") not in ends:
        return "the session's stop reason is not the end of a turn" if field(result, "stop_reason", "result") is None \
            else f"the session stopped with {_field(field(result, 'stop_reason', 'result'))}, not {' or '.join(ends)}"
    if field(result, "subtype") != "success" or field(result, "is_error", "result"):
        return f"the session ended with {field(result, 'subtype')}"
    if classify(child)[0] is not None:  # a session cause, or any error the result reports, with an ordinary end
        return "the session's result reports an error"
    return None


def abnormal(child, ends=("end_turn",)):
    """R10.5: every end that is not a clean answer, with its cause; None for a clean one."""
    return stream_fault(child) or end_fault(child, ends)


PRESSURE_POLL, PRESSURE_WAIT = 15, 600  # seconds between two readings; the longest wait before a session


def memory_pressure():
    """The kernel's memory pressure level (macOS; 1 is normal), or None where the system gives no reading."""
    try:
        done = subprocess.run(["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"], capture_output=True,
                              text=True, timeout=10, env={"PATH": "/usr/bin:/bin"})
        return int(done.stdout) if done.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class _Claude:
    """What the reader and the judge share: the command line, the account, the folders it uses, the spacing between
    sessions (outside every limit; one clock, the account's, for reader, control and judge) and the session now
    running."""
    kind = None  # "reader" or "judge": whose choices of model and effort hold

    def __init__(self, account, *, spacing=0.0, python=None, pressure_gate=False, model=None, effort=None):
        self.model, self.effort = model_choice(self.kind, model, effort)
        check_spacing(spacing)
        self.account, self.claude, self.spacing = account, account.claude, float(spacing)
        self.pressure_gate = pressure_gate
        self.home, self.temp = account.home, account.temp
        self.python = python or sys.executable
        self.current, self.last = None, None

    def pause(self):
        """The spacing since the last session of any kind; called before a session's clock starts, on the caller's
        thread, so a real session started off the main thread is refused here, before anything is launched: only
        there can an interrupt be held until the child's group is proven gone (the command line runs on it)."""
        if threading.current_thread() is not threading.main_thread():
            raise RehearsalError("a claude-p session runs only on the main thread")
        ended_at = getattr(self.account, "ended_at", None)
        left = 0.0 if ended_at is None else ended_at + self.spacing - time.monotonic()
        for _ in range(max(0, math.ceil(left / POLL))):  # a count of slices; an interrupt ends the pause
            if INTERRUPTS.pending():
                break
            time.sleep(min(POLL, left))
            left -= POLL
        end = time.monotonic() + PRESSURE_WAIT
        while self.pressure_gate and not INTERRUPTS.pending():  # a part of the pause
            level = memory_pressure()
            if time.monotonic() >= end:  # elapsed, readings included, before any reading counts: nothing is launched
                raise MemoryPressure()
            if level == 1:
                break
            until = min(time.monotonic() + PRESSURE_POLL, end)  # the next reading: at most at the end of the wait
            while not INTERRUPTS.pending() and time.monotonic() < until:
                time.sleep(max(0.0, min(POLL, until - time.monotonic())))
        if not INTERRUPTS.pending():
            same_program(self.account)

    def cancel(self):
        current = self.current
        if current is not None:
            current["cancelled"].set()
            if current.get("child") is not None:
                current["child"].stop()

    @property
    def cleanup_grace(self):
        return cleanup_budget()

    def bound_unknown(self, child, failed, sound=True):
        """A bound on loss, not a classification: an error result that names no cause (``classify``: "unknown") is a
        failed session, but ``UNKNOWN_IN_A_ROW`` such sessions in a row (reader, control and judge alike) stop the run
        as a provider stop whose word is "unknown", so that an undocumented shape of a provider's failure cannot fail
        a whole run one session at a time."""
        kind, details = classify(child)
        streak = getattr(self.account, "unknown_in_a_row", 0) + 1 if failed and sound and kind == "unknown" else 0
        self.account.unknown_in_a_row = streak % UNKNOWN_IN_A_ROW
        if streak >= UNKNOWN_IN_A_ROW:
            raise ProviderStop({**details, "error": "unknown"})

    def force_stop(self):
        if self.current is not None and self.current.get("child") is not None:
            self.current["child"].kill()

    def base_flags(self):
        effort = [] if self.effort is None else ["--effort", self.effort]
        return ["-p", "--model", self.model, *effort, "--output-format", "stream-json", "--verbose", "--input-format", "text",
                "--tools", "", "--strict-mcp-config", "--permission-mode", "dontAsk", "--permission-prompts", "none",
                "--setting-sources", "", "--disable-slash-commands", "--no-session-persistence"]

    def runs_on(self):
        """What the fingerprint binds of the model and the program (the effort stands in the flags too)."""
        return {"model": self.model, "effort": self.effort, "version": self.account.version,
                "program": (getattr(self.account, "program", None) or {}).get("sha256")}

    def run_child(self, flags, stdin_text, seconds, on_event, raw_path=None, *, deadline=None, left=None, later=None,
                  told=None):
        """One child within the session's deadline (or ``seconds`` from now), input writing included.
        Returns (child, ended by itself, files the command line kept for the folder or ``UNINSPECTED``, the folder's
        name). Before the launch the folders this session owns are written to ``left`` as pending (a list that cannot
        be written refuses the session); they are marked clean only when the folders were removed and nothing was
        kept; folders that existed before and hold kept files are added to look at, never to delete. ``later()``: seconds
        the deadline has moved by (what a call waited for set-up V's model). ``told()``: whether that load has said how it
        ended; the tool server is left to say so, for ``LOAD_SECONDS`` at most, after a child that ended by itself."""
        deadline = time.monotonic() + seconds if deadline is None else deadline
        current = self.current = self.current or {"cancelled": threading.Event(), "child": None}
        cwd = tempfile.mkdtemp(dir=self.temp)
        tmp = tempfile.mkdtemp(dir=self.temp)
        folder = session_folder(cwd, self.home)
        marker = Path(raw_path).parent / f"child-{secrets.token_hex(6)}.process.json" if raw_path else None
        cleaned, counted, kept, places, listed, entry = False, False, 0, set(), False, secrets.token_hex(6)
        owned, inspected, named, since = [("working folder", cwd), ("temp folder", tmp)], False, {}, None

        def placed(what, place):  # a place to look at: the files it holds now and the launch's second
            with contextlib.suppress(OSError, ValueError):
                return what, place, {"files": count_files(place), "since": since}
            return what, place, {"since": since}

        def watched(event, child):  # the proof first; then the memory folder a first message names is listed at once
            try:  # a line that cannot be written fails the handler (the child is stopped), never hides a failed proof
                on_event(event, child)
            finally:
                if listed and event.get("type") == "system" and event.get("subtype") == "init":  # each one's
                    place = memory_folder(event, folder, cwd)
                    if place and place not in named:
                        named[place] = False  # True once its line is written: else never clean
                        note_left(left, entry, self.home, look=[placed("memory folder", place)])
                        named[place] = True

        try:
            before = [] if existed(folder) is False else [("session folder", folder)]  # or cannot tell: look only
            owned += [] if before else [("session folder", folder)]  # made by this session, if at all
            if left is not None:
                try:
                    note_left(left, entry, self.home, "pending", delete=owned, **({"look": before} if before else {}))
                except OSError:
                    raise RouteError("the list of what the command line may leave could not be written") from None
                listed = True
            try:
                found = count_files(folder)
            except OSError:
                raise RouteError("the command line's session folder could not be inspected") from None
            if found:
                raise RouteError("the command line's session folder for a new working folder is not empty")
            inspected = True  # seen, and empty
            since = int(clock_gettime(CLOCK_REALTIME))  # files' own clock (the clock at T never moves it)
            if before and listed:  # a folder only to look at: what it held before the launch, and the launch's time
                try:
                    note_left(left, entry, self.home, look=[placed(*before[0])])
                except OSError:
                    raise RouteError("the list of what the command line may leave could not be written") from None
            if current["cancelled"].is_set() or INTERRUPTS.pending():
                raise RouteError("cancelled before the command line started")
            if marker:
                private_write(marker, json.dumps({"pid": None}))  # an interrupted launch stays uncertain
            child = current["child"] = Child([self.claude, *flags], child_env(self.claude, tmp, self.home), cwd)
            child.model = self.model
            if marker:
                with whole(marker) as stream:
                    json.dump({"pid": child.proc.pid}, stream)
            child.start(stdin_text, watched)
            if current["cancelled"].is_set():
                child.stop()
            if later is not None:
                while not child._leader(deadline + (given := later())) and later() > given and not INTERRUPTS.pending():
                    time.sleep(POLL)  # a call waits for the model as the limit passes
                deadline, begun = deadline + later(), time.monotonic()
                while child.proc.poll() is not None and time.monotonic() < begun + LOAD_SECONDS and not (
                        told() or child.stopping.is_set() or current["cancelled"].is_set() or INTERRUPTS.pending()):
                    if child.group_gone(0):  # it looks once, and sleeps
                        break
                deadline += time.monotonic() - begun  # no part of the session's time
            ended = child.wait(deadline) and not current["cancelled"].is_set()
            # The one reading of the clock that decides step 1: the limit covers the session from its start through
            # its preparation, the launch, the child's run and the reading of its end, and nothing after. A stop the
            # harness began before the deadline (a gate stop, a call outside the list) is not a timeout.
            ended_at = time.monotonic()
            child.timed_out = ended_at > deadline and (child.stop_started is None or child.stop_started > deadline)
            ended = ended and not child.timed_out
            cleaned = True
            child.cancelled = current["cancelled"].is_set() and not child.timed_out
            places = {memory_folder(e, folder, cwd) for e in child.events
                      if e.get("type") == "system" and e.get("subtype") == "init"} - {None} | set(named)  # as
            # resolved at the end and as resolved when each first message came: every one counted before "clean"
            try:
                if any(isinstance(place, Unresolved) for place in places):
                    raise OSError("a memory folder that cannot be resolved")
                kept = count_files(folder) + sum(count_files(Path(place)) for place in places)  # those folders only
            except (OSError, ValueError):
                kept = UNINSPECTED
            counted = True
            if raw_path is not None:  # private, as the command line gave it (nothing is replaced, R10)
                try:
                    private_write(raw_path, b"".join(child.raw))
                    private_write(str(raw_path) + ".stderr", "".join(child.errors))
                except OSError:
                    child.artifact_error = True  # step 2; mapping and the timeout decision still run
            return child, ended, kept, Path(cwd).name
        except BaseException as error:
            self.account.unknown_in_a_row = 0  # no error result from a sound stream: the streak ends here
            if current.get("child") is not None and not cleaned:
                current["child"].stop()
                current["child"].wait(time.monotonic() + cleanup_budget())  # the group proven gone, else Stuck
                cleaned = True
            if current.get("child") is not None and isinstance(error, Exception) and not isinstance(
                    error, (Stuck, RouteError)):  # it launched: a session that ran, its tokens unknown
                raise RouteError(f"the session failed after its launch ({type(error).__name__})",
                                 {"sessions": 1, "usage_unknown": 1}) from error
            raise
        finally:
            if marker and cleaned:
                _remove_file(marker)
            self.current, self.account.ended_at = None, time.monotonic()
            gone = [_remove_empty(cwd), _remove_empty(tmp)]
            launched = current.get("child") is not None
            places |= set(named)
            unlisted = not all(named.values())  # its line failed: never clean
            look = [("memory folder", place, {"since": since}) for place in sorted(places) if not named.get(place)
                    and os.path.lexists(place)]  # not on the list yet; its files before are not known here
            if listed:  # never in place of the session's own end (a stop, an interrupt): else it stays pending
                with contextlib.suppress(OSError):  # clean: inspected empty, group gone, folders gone, none kept
                    if all(gone) and inspected and not unlisted and (not launched or (counted and not kept)):
                        note_left(left, entry, self.home, "clean")
                    elif look:  # a memory folder not yet on the list (counted or not): listed now
                        note_left(left, entry, self.home, look=look)


class ClaudeReader(_Claude, SessionRoute):
    """The reader route ``claude-p``: one fresh, unsaved session for each case and arm (R1, R3, R4)."""
    name, kind = "claude-p", "reader"

    def flags(self, config, system):
        """``config`` None: a set-up without tools, no tool server and nothing allowed."""
        served = [] if config is None else ["--mcp-config", config, "--allowedTools", f"{PREFIX}*"]
        return [*self.base_flags(), *served, "--max-turns", str(LIMIT + 2), "--system-prompt", system]

    def fingerprint(self):
        """The model and effort, the command line's version and checksum, the exact flags, the login's private
        identity, the spacing."""
        shape = {**self.runs_on(), "flags": self.flags("<config>", "<system>"),
                 "switches": SWITCHES, "server": SERVER, "login": self.account.identity, "spacing": self.spacing}
        return sha256(json.dumps(shape, sort_keys=True).encode()).hexdigest()

    def setting(self):
        """The fingerprint without the login and the spacing. The command line does show the model the account's address
        (README), but a run is bound to one login, so A and S of a run share it and their difference is safe; a
        test's runs may need more than one. The record says which runs had another (``login``)."""
        return sha256(json.dumps({**self.runs_on(), "flags": self.flags("<config>", "<system>"), "switches": SWITCHES,
                                  "server": SERVER}, sort_keys=True).encode()).hexdigest()

    def login(self, test):
        """A code that is the same for one login within one ``test`` (its case file's hash) and says nothing else."""
        return sha256(f"{test}\0{self.account.identity}".encode()).hexdigest()

    def server_config(self, spec_path, home):
        server = str(Path(__file__).resolve().with_name("gate_server.py"))
        return json.dumps({"mcpServers": {SERVER: {"command": self.python, "args": ["-I", "-B", server, spec_path],
                                                   "env": {"HOME": home, "HERMES_HOME": home}}}})

    def session(self, prompt, tools, spec, seconds):
        started = time.monotonic()
        self.current = {"cancelled": threading.Event(), "child": None}
        try:
            return self._session(prompt, tools, spec, seconds, started)
        finally:
            self.current = None

    def _session(self, prompt, tools, spec, seconds, started):
        spec = {k: str(Path(v).resolve()) if k in ("private", "home", "root", "folder", "export") and v else v
                for k, v in spec.items()}
        names = [PREFIX + tool["name"] for tool in tools]
        work = Path(spec["private"])
        tag = secrets.token_hex(6)
        self.stream = f"stream-{tag}.jsonl"  # of the session asked last: its private line names it
        log_path, spec_path = work / f"gate-{tag}.jsonl", work / f"gate-{tag}.json"
        if tools:
            private_write(spec_path, json.dumps({**{k: v for k, v in spec.items() if k != "private"},
                                                 "definitions": tools, "log": str(log_path)}))
        state = {"proof": "the session gave no first message", "seen": 0, "stop": None, "uses": {}, "results": [],
                 "requests": [], "histories": [], "first": None, "read": 0, "gate": [], "outside": False,
                 "twice": False, "bad_id": False, "alike": spec.get("alike", False),
                 "names": names}

        def gate_entries():
            if log_path.exists():  # whole lines only: the gate may be writing one
                with open(log_path, "rb") as stream:
                    stream.seek(state["read"])
                    lines = stream.read().split(b"\n")[:-1]
                state["read"] += sum(len(line) + 1 for line in lines)
                state["gate"] += [entry for entry in (json.loads(line) for line in lines if line.strip())
                                  if "started" not in entry]
            for entry in state["gate"]:
                if entry.get("stop") and not state["stop"]:
                    state["stop"] = entry["stop"]
            return state["gate"]

        def on_event(event, child):
            if first_message(state, event, child, tools=names,
                             servers=[(SERVER, "connected")] if tools else []):
                return
            kind = event.get("type")
            if kind == "assistant":
                message = event.get("message") or {}
                if message.get("id") not in state["requests"]:
                    state["requests"].append(message.get("id"))
                    state["histories"].append([use_id for use_id, _, _ in state["results"]])
                    if state["first"] is None:
                        state["first"] = message.get("usage", {}) if message.get("usage") is not None else {}
                for block in message.get("content") or []:
                    if not (isinstance(block, dict) and block.get("type") == "tool_use"):
                        continue
                    name, arguments, use_id = block.get("name"), block.get("input"), block.get("id")
                    if not names:  # a set-up without tools: a tried call is counted and never ends the session
                        state["outside"] = True
                        fresh = isinstance(use_id, str) and use_id not in state["uses"]
                        state["uses"][use_id if fresh else f"{len(state['uses'])}/{use_id}"] = (name, arguments)
                        continue
                    if name not in names:  # R11.1: decided from the model's own block, not from what follows
                        state["outside"] = True
                        child.stop()
                    if not (isinstance(use_id, str) and CALL_ID.fullmatch(use_id)):  # step 3
                        state["bad_id"] = True
                        child.stop()
                        continue
                    if use_id in state["uses"]:  # step 3: an id twice fails the session
                        state["twice"] = True
                        child.stop()
                        continue
                    state["uses"][use_id] = (name, arguments)
            elif kind == "user":
                for block in (event.get("message") or {}).get("content") or []:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        state["results"].append((block.get("tool_use_id"), _content_text(block.get("content")),
                                                  block.get("is_error") is True))  # an error result, exactly
            gate_entries()
            if state["stop"]:
                child.stop()

        command = self.flags(self.server_config(str(spec_path), spec["home"]) if tools else None, prompt.system)
        try:
            child, ended, kept, folder = self.run_child(command, prompt.user, seconds, on_event,
                                                        work / self.stream, deadline=started + seconds,
                                                        left=work.parent / LEFT,
                                                        **({"later": lambda: waited(said(log_path)), "told": lambda: without_vectors(
                                                            said(log_path)) != UNKNOWN} if spec.get("vectors") else {}))
        except Exception as error:  # Stuck (3) and a stop keep their place; then the route's stop; then the rest
            if not isinstance(error, (Stuck, ProviderStop)):
                route_stop(state, None, getattr(error, "usage", None) or {"sessions": 1, "usage_unknown": 1},
                           self.account)
            raise
        finally:
            _remove_file(spec_path)
        usage = {"sessions": 1, "usage_unknown": 1}  # the stop's, when the session's end cannot be read
        try:  # the route's stop first: no step after the child's end may turn a rejected proof into a failure
            result = next((e for e in reversed(child.events) if field(e, "type") == "result"), None)
            usage = mapped_usage(result, state["first"])
            usage["retries"] = retries(child)
        finally:
            route_stop(state, child, usage, self.account)
        gate_entries()
        state["silent"] = bool(spec.get("vectors")) and without_vectors(state["gate"]) == UNKNOWN
        outcome, reply, cause = self.outcome(state, child, result, ended, kept)
        try:
            if outcome == "provider stop":
                raise provider_failure(child)
            self.bound_unknown(child, outcome == "route error", not (state["proof"] or stream_fault(child) or kept or any(
                entry.get("stop") == "gate error" for entry in state["gate"])))  # a session whose gate failed: none
        except ProviderStop as stop:
            stop.usage, self.account.unknown_in_a_row = usage, 0  # III: counted apart; a stop starts the streak again
            raise
        exchange, exchange_ids = [], []
        log = [{"request": i + 1} for i in range(len(state["requests"]))] + state["gate"]
        if cause:  # private: why the session is not an answer
            log.append({"failed": outcome, "cause": cause})
        by_id = {use_id: (text, error) for use_id, text, error in state["results"] if isinstance(use_id, str)}
        served = [entry for entry in state["gate"] if entry.get("listed") and "sha256" in entry]
        for use_id, (name, arguments) in state["uses"].items():
            text, error = by_id.get(use_id, ("", False))
            entry = {"name": name[len(PREFIX):] if str(name).startswith(PREFIX) else name,
                     "arguments": arguments if isinstance(arguments, dict) else {}, "result": text,
                     "refused": error or name not in names}
            gated = next((g for g in served if g["sha256"] == sha256(text.encode()).hexdigest()), None)
            if gated is not None and gated.get("elided"):
                entry.update(name=OMITTED, arguments={})
            if gated is not None and gated.get("notice"):
                entry["notice"] = gated["notice"]
                suffix = "\n\n" + gated["notice"]
                if text.endswith(suffix):
                    entry["result"] = text[:-len(suffix)]
            exchange.append(entry)
            exchange_ids.append(use_id)
        usage["folder_quoted"] = int(isinstance(reply, str) and folder in reply)  # R10.2: counted, never replaced
        usage["outside_list"] = int(state["outside"])  # R11.1: counted for each arm, whatever decided the outcome
        usage["model_refusals"] = refused(child)  # the model's own refusal, on the pinned model, from its evidence
        last = next((e for e in reversed(state["gate"]) if "tool_calls" in e), {})
        gate = {**{key: last.get(key, 0) for key in ("tool_calls", "refused", "tool_bytes", "tool_seconds", "tool_timeouts")},
                "shortfalls": last.get("shortfalls", {})}
        if spec.get("vectors"):
            gate.update(searches_by_meaning=last.get("searches_by_meaning", 0),
                        without_vectors=without_vectors(state["gate"]))
        if not tools:  # no gate counted them: the calls the reader tried, each refused by the command line
            gate.update(tool_calls=len(state["uses"]), refused=len(state["uses"]))
        size = len((prompt.system + prompt.user + json.dumps(tools)).encode("utf-8"))
        sizes = [size + len(json.dumps([entry for use_id, entry in zip(exchange_ids, exchange)
                                      if use_id in history]).encode("utf-8")) for history in state["histories"]]
        return SessionResult(outcome, reply, exchange, log, usage, gate, len(state["requests"]),
                             sum(sizes) if sizes else size + 2, cause)

    @staticmethod
    def to_match(state):
        """Step 4: the listed calls of the stream that are matched. When the gate stopped the session at the limit
        of calls or at the room, a call that comes after the stop's own call in the stream and has no gate entry
        (the rest of a request the harness then ended) is left out; every other listed call is matched."""
        order = [use_id for use_id, (name, _) in state["uses"].items() if name in state["names"]]
        entries = [entry for entry in state["gate"] if "sha256" in entry or entry.get("stop")]
        entered = {entry.get("call") for entry in entries}
        stop = next((entry.get("call") for entry in entries if entry.get("stop") in GATE_STOPS), None)
        if stop in order:
            cut = order.index(stop)
            order = [use_id for i, use_id in enumerate(order) if i <= cut or use_id in entered]
        return order, entries

    @staticmethod
    def unmatched(state, order, entries):
        """Step 5 (R11.2): each listed call has its one entry in the gate's log, and each entry its call, matched by
        the call's id and the tool's name; a call answered with the stop at the limit or the room logs its stop
        entry, matched the same way. Every answer needs a unique call in the stream; answers for matched calls
        are compared with their own gate entries by hash. Calls left out after a gate stop need no entry, and an
        answer for one must be an error result.
        Returns the cause of a difference, or None."""
        calls = {use_id: state["uses"][use_id][0][len(PREFIX):] for use_id in order}
        ids = [entry.get("call") for entry in entries]
        if len(set(ids)) != len(ids):
            return "the gate's log holds a call twice"
        for entry in entries:
            if entry.get("call") not in calls:
                return "the gate's log holds an entry without its call in the stream"
            if entry.get("tool") != calls[entry["call"]]:
                return "the gate ran another tool than the stream's call"
        if set(calls) - set(ids):
            return "a listed call in the stream has no entry in the gate's log"
        seen = {}
        for use_id, text, error in state["results"]:
            if not isinstance(use_id, str) or use_id not in state["uses"]:
                return "the stream holds an answer without its matched call"
            if use_id in seen:
                return "an answer for a call appears twice in the stream"
            if use_id not in calls and not error:  # left out after a gate stop: only an error may answer it
                return "the stream holds a successful answer for a call left out after the gate's stop"
            seen[use_id] = text
        for entry in entries:
            text = seen.get(entry["call"])
            if text is None:
                if entry.get("stop") in GATE_STOPS:  # only this stop's answer may not have been shown
                    continue
                return "a listed call has no answer in the stream"
            if text.startswith(PERSISTED):
                return "a tool answer was replaced by the command line's preview"
            if sha256(text.encode()).hexdigest() != entry.get("sha256"):
                return "the answer the model saw for a call is not the one the gate gave it"
        return None

    @staticmethod
    def ended_on_calls(state, child, result, cause):
        """A session with a call that ended by itself without a reply: on a call at its turn limit, or with an empty
        text. No refusal and no limit of the model's own may stand in it (``BAD_STOPS``)."""
        on_a_call = field(result, "subtype") == "error_max_turns" or (
            field(result, "stop_reason", "result") == "tool_use" and classify(child)[0] is None)
        stops = {field(result, "stop_reason", "result")} | {field(e, ("message", "stop_reason"), "assistant")
                                                            for e in child.events}
        return bool(state["uses"]) and (not cause or on_a_call) and not stops & BAD_STOPS.keys() and not refused(child)

    @staticmethod
    def without_tools(state, child, result, ended):
        """Set-up S after steps 0 to 2: no list, no gate and nothing to match. No tool may have answered. A reply
        counts whether or not a call was tried before it; a session that tried one and then ended by itself with no
        reply (on a call at its turn limit, or with an empty text) is the set-up's own answer: "tried call"."""
        if any(not error for _, _, error in state["results"]):
            return "route error", None, ANSWERED
        if not ended:
            return "route error", None, "the session was stopped"
        cause, reply = end_fault(child), field(result, "result", "result")
        if not cause and reply and reply.strip():
            return "reply", reply, None
        if ClaudeReader.ended_on_calls(state, child, result, cause):
            return "tried call", None, None
        return "route error", None, cause or "the session gave an empty result"

    def outcome(self, state, child, result, ended, kept):
        """The one order of decisions; the first that applies decides (the README gives the same order):
        0. provider stop, after sound-stream and first-message proof, before timeout and end checks:
           provider evidence must be trustworthy; a failed provider request says nothing about an arm.
           Reader and control share this order; the judge uses the same provider precedence.
        1. the session went over its time limit (or was cancelled): "timeout", whatever arrives after the limit; the
           limit runs from the session's start to the reading of the child's end, and the clock is read once, there;
        2. the stream is not sound (a line that cannot be read or is not UTF-8, a crash of its reader, a compaction,
           a hook, more than one result, an event before the first message, no first message or a second one, files
           the command line kept, a failure of the gate, in set-up V its silence on its vectors): a failure with its cause. Before all of these, a first
           message that came and failed its proof, or another model's message, stops the run (``route_stop``);
        3. a call outside the list, or a call id that is missing, not a plain id or twice in the stream: a failure;
        4. the gate stopped the session at the limit of calls or with the room used up: that outcome, once the
           calls up to the stop match as in 5 (calls after the stop with no gate entry are left out);
        5. every listed call matched with its own gate entry by id and tool name, and each answer by hash: a
           difference is a failure;
        6. the stop reason is the ordinary end of a turn and the result is not empty: "reply"; else a failure, but in a
           run that also asks set-up S a session that ended by itself on its calls is "tried call", as in S.
        A set-up without tools leaves steps 3 to 6 for ``without_tools``.
        Returns (outcome, reply, private cause)."""
        stopped = provider_failure(child)
        gate_failed = any(entry.get("stop") == "gate error" for entry in state["gate"])
        if stopped and not (state["proof"] or stream_fault(child) or kept or gate_failed):
            return "provider stop", None, str(stopped)
        if child.timed_out or child.cancelled:  # 1: decided by run_child's one reading of the clock
            return "timeout", None, "the session was over its time limit" if child.timed_out else "cancelled"
        cause = (stream_fault(child) if child.crashed or child.failed else None) or state["proof"] or \
            stream_fault(child) or \
            kept_cause(kept, "session") or \
            ("the gate failed" if gate_failed else None) or \
            ("the gate did not say whether it had its vectors" if state.get("silent") else None)
        if cause:  # 2
            return "route error", None, cause
        if not state["names"]:
            return self.without_tools(state, child, result, ended)
        if state["outside"]:  # 3
            return "route error", None, OUTSIDE
        if state["bad_id"]:
            return "route error", None, "a call id is missing or not a plain id"
        if state["twice"]:
            return "route error", None, "a call id appears twice in the stream"
        order, entries = self.to_match(state)
        cause = self.unmatched(state, order, entries)
        if state["stop"] in GATE_STOPS:  # 4
            return ("route error", None, cause) if cause else (state["stop"], None, None)
        if cause:  # 5
            return "route error", None, cause
        if not ended:  # the route stopped it for none of the reasons above: never a reply
            return "route error", None, "the session was stopped"
        cause = end_fault(child)  # 6
        reply = field(result, "result", "result")
        empty = not reply or not reply.strip()
        if state.get("alike") and (cause or empty) and self.ended_on_calls(state, child, result, cause):
            return "tried call", None, None  # a run that asks S too: the same ending counts the same
        if cause:
            return "route error", None, cause
        if empty:
            return "route error", None, "the session gave an empty result"
        return "reply", reply, None


def judge_text(item):
    """What the judge reads: what the scripted judge gets, in the same order, never the arm."""
    return (f"Question: {item['question']}\nExpected answer: {item['expected']}\n"
            f"Stale answer: {item['stale'] or '(none)'}\nReply: {item['reply']}\n"
            f"Marks: {'; '.join(item['marks'])}\nGive the one mark that fits the reply.")


class ClaudeJudge(_Claude, Judge):
    """The judge route ``claude-p`` (R7): one call for each reply, no tool server, its one tool the command line's
    structured-output tool, the answer bound to the list of marks by a schema. Its first message is proved as the
    reader's is. ``last`` holds the usage and time of the latest call; ``private``, when the chain sets it, is the
    folder where each call's raw stream and error output are kept (mode 600)."""
    name, kind = "claude-p", "judge"
    session_judge = True
    private = None

    def __init__(self, account, *, text=JUDGE_SYSTEM, **options):
        """``text``: the judge's whole instruction (its system text)."""
        super().__init__(account, **options)
        self.text = text

    def flags(self, schema):
        return [*self.base_flags(), "--max-turns", "3", "--system-prompt", self.text, "--json-schema", schema]

    def fingerprint(self):
        shape = {**self.runs_on(), "flags": self.flags("<schema>"),
                 "switches": SWITCHES, "login": self.account.identity, "spacing": self.spacing}
        return sha256(json.dumps(shape, sort_keys=True).encode()).hexdigest()

    @INTERRUPTS.counted()
    def mark(self, item, seconds=600.0):
        """Provider stop follows sound-stream proof and precedes timeout/end checks, as for reader/control."""
        self.pause()
        if INTERRUPTS.pending():  # nothing runs yet: an interrupt in the pause ends the call at once, set up, no tokens
            INTERRUPTS.end(usage={})
        started = time.monotonic()
        schema = json.dumps({"type": "object", "properties": {"mark": {"type": "string", "enum": list(item["marks"])}},
                             "required": ["mark"], "additionalProperties": False})
        state = {"proof": "the judge gave no first message", "seen": 0, "first": None, "outside": False}

        def on_event(event, child):
            if first_message(state, event, child, tools=["StructuredOutput"], servers=[]):
                return
            if event.get("type") == "assistant":
                message = event.get("message") or {}
                if state["first"] is None:
                    state["first"] = message.get("usage", {}) if message.get("usage") is not None else {}
                if any(isinstance(block, dict) and block.get("type") == "tool_use"
                       and block.get("name") != "StructuredOutput" for block in message.get("content") or []):
                    state["outside"] = True  # R11.1 for the judge: a valid mark after it does not count
                    child.stop()

        raw = Path(self.private) / f"judge-stream-{secrets.token_hex(6)}.jsonl" if self.private else None
        try:
            child, ended, kept, _ = self.run_child(self.flags(schema), judge_text(item), seconds, on_event, raw,
                                                  deadline=started + seconds,
                                                  left=Path(self.private) / LEFT if self.private else None)
        except (Stuck, ProviderStop):
            raise
        except Exception as error:  # a launch, a thread start or a route error: the clock decides first
            usage = getattr(error, "usage", None) or {}
            route_stop(state, None, usage or {"sessions": 1, "usage_unknown": 1}, self.account)  # a rejection first
            self.last, INTERRUPTS.ran = ({"usage": usage, "seconds": round(time.monotonic() - started, 3)}
                                         if usage.get("sessions") else None), {"usage": usage}
            if time.monotonic() > started + seconds:  # the clock decides first: a failure after the deadline is a timeout
                raise RouteError("the call was over its time limit", usage) from error
            raise
        usage = {"sessions": 1, "usage_unknown": 1}  # the stop's, when the session's end cannot be read
        try:
            result = next((e for e in reversed(child.events) if field(e, "type") == "result"), None)
            usage = mapped_usage(result, state["first"])
            usage["retries"] = retries(child)
            self.last, INTERRUPTS.ran = {"usage": usage, "seconds": round(time.monotonic() - started, 3)}, \
                {"usage": usage}
        finally:  # first, and whatever failed above: an interrupt counted meanwhile keeps the stop's cause
            route_stop(state, child, usage, self.account)
        if INTERRUPTS.pending():  # its own wait saw it: the group is proven gone; the judging ran, counted apart
            INTERRUPTS.end(usage=usage)
        given = field(result, ("structured_output", "mark"), "result")
        stopped = provider_failure(child)
        if stopped and not (state["proof"] or stream_fault(child) or kept):
            stopped.usage, self.account.unknown_in_a_row = usage, 0
            raise stopped
        cause = ("the call was over its time limit" if child.timed_out or child.cancelled else None) or \
            stream_fault(child) or state["proof"] or kept_cause(kept, "call") or \
            (OUTSIDE if state["outside"] else None) or \
            ("the call was stopped" if not ended else None) or end_fault(child, ends=("tool_use",)) or \
            (None if isinstance(given, str) and given.strip() else "the judge gave no structured mark") or \
            (None if given in item["marks"] else "the judge gave a mark outside the list")  # R11.5
        try:
            self.bound_unknown(child, bool(cause) and not (child.timed_out or child.cancelled),
                               not (state["proof"] or stream_fault(child) or kept))
        except ProviderStop as stop:
            stop.usage = usage
            raise
        if cause:
            raise RouteError(cause, usage)
        return given
