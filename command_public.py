"""What /lcm answers when nobody unlocked it: four reading commands, safe to type in a shared chat.

Hermes lets everybody who may talk to the agent type a plugin's command, in a group too, unless the operator
listed admins (``group_allow_admin_from``), and it knows no right for a single subcommand. So without
``LCM_ENABLE_SLASH_COMMAND=1`` only the commands below answer, and outside a local window status and doctor
keep only the lines named here: a line that is not on the list (a folder, a chat key, an id of another chat,
the text of an error) stays out, also one that a later version adds.
"""

from __future__ import annotations

from collections.abc import Callable
import logging
import re
import threading

from .command_auth import Decision, NO_PROFILE_DATABASE, OPEN_PROFILE
from .command_doctor import WHOLE_STORE_CHECKS
from .command_router import ROUTES
from .diagnostics import DAMAGED_STORE

logger = logging.getLogger(__name__)
READING = frozenset({"status", "map", "map json", "doctor"})
# The names Hermes gives its own windows; every other name, and none at all, counts as a shared chat.
LOCAL_WINDOWS = frozenset({"cli", "tui", "desktop", "local"})
_SHARED_LINES = {
    "status": frozenset({
        "compaction_progress", "no_progress_hold",
        "overflow_recovery_failed", "overflow_recovery_failed_at",
        "plugin_version", "database_size", "compression_count", "total_compactions", "compaction stuck", "cover_notes",
        "last_compression_status", "context_length", "context_threshold", "threshold_tokens", "last_input_tokens",
        "token_counter", "store_messages", "dag_nodes", "note", "embedding_backlog_summaries",
        "embedding_backlog_chunks", "embedding_incremental_failures",
    }),
    # issues holds fixed names such as messages_fts, never the text of an error.
    "doctor": frozenset({"status", "plugin_version", "database_size", "messages_total", "compaction stuck", "issues", "index_checks",
                         "compaction_progress", "no_progress_hold", "overflow_recovery"}),
}
# LCM-X's warning in the chat says that /lcm doctor reports why older messages left the view (survival_fit.py).
# The advice further down starts with the same name and stays out.
_WHY = ("- survival_fit: applied ", "- survival_fit: attempted ")
_SHORT = ("This is the short form for chats. The full answer names folders and other chats: type the same command in "
          "Hermes' terminal or desktop app.")
_LEFT_OUT = ("Left out here, because chats would wait for them: SQLite's check of the file, and the full check of the word "
             "index. Hermes' terminal and desktop app run both.")
_WHAT_TO_DO = "What to do stands in the full answer: type /lcm doctor in Hermes' terminal or desktop app."
_NOT_LOADED = "LCM-X is not loaded for this chat yet. Send the agent one message, then type the command again."
_FAILED = "LCM-X could not answer here. Type the same command in Hermes' terminal or desktop app to see why."
_BUSY = "LCM-X is already checking its database. Wait for that answer, then type the command again."
_UNKNOWN = "This /lcm command is locked, or there is no such command."
_TO_UNLOCK = "run\n`hermes config set LCM_ENABLE_SLASH_COMMAND 1` and restart Hermes."
HELP = f"""LCM-X commands
- /lcm or /lcm status: how this chat's memory is doing
- /lcm map: what fills the prompt and what the last compaction did, in numbers
- /lcm doctor: checks the database and the settings; it repairs nothing itself
- /lcm help: this list
The other commands list, copy, change or delete stored data (backup, rollups, embed, doctor repair and more) and are
locked. To unlock them for everybody who may type commands to this agent, {_TO_UNLOCK}"""
# The advice of status and doctor names commands that repair or fill something. They are locked where this file answers.
_NAMES_A_LOCKED_ONE = re.compile("/lcm (?:%s)(?![\\w-])" % "|".join(sorted(
    {" ".join(route.path[:2]) for route in ROUTES} - READING - {"help"})))
_LOCKED_ADVICE = ("Only /lcm status, map, doctor and help answer now; the other /lcm commands named above are locked. To unlock "
                  f"them for everybody who may type commands to this agent, {_TO_UNLOCK}")

_doctor_running = threading.Lock()


def answer(raw_args: str | None, platform: str, run: Callable[[], str]) -> str:
    """The locked /lcm: *run* gives the full answer and is called for a reading command only."""
    path = " ".join((raw_args or "").lower().split()) or "status"
    if path == "help":
        return HELP
    if path not in READING:
        return f"{_UNKNOWN}\n\n{HELP}"
    local = str(platform or "").strip().lower() in LOCAL_WINDOWS
    if path != "doctor":
        text = _run(run, path, local)
    elif not _doctor_running.acquire(blocking=False):  # it reads the whole database: one at a time
        return _BUSY
    else:
        deep = WHOLE_STORE_CHECKS.set(local)
        try:
            text = _run(run, path, local)
        finally:
            WHOLE_STORE_CHECKS.reset(deep)
            _doctor_running.release()
    # In a local window a message to the agent cannot cure another profile: there that refusal keeps its own words.
    if text == Decision.OWNERSHIP_UNPROVEN.value or (text == Decision.PROFILE_MISMATCH.value and not local):
        return _NOT_LOADED
    if text in (NO_PROFILE_DATABASE, OPEN_PROFILE):
        return text if local else _NOT_LOADED
    if not local:
        return _shared(path, text)
    return f"{text}\n\n{_LOCKED_ADVICE}" if _NAMES_A_LOCKED_ONE.search(text) else text


def _run(run: Callable[[], str], path: str, local: bool) -> str:
    try:
        return run()
    except Exception:  # raised in a chat, Hermes would call the command unknown: a store newer than this LCM-X, say
        if local:
            raise
        logger.warning("/lcm %s failed in a chat", path, exc_info=True)
        return ""  # _shared answers _FAILED


def _shared(path: str, text: str) -> str:
    if text.startswith(DAMAGED_STORE):
        return f"{DAMAGED_STORE}. {_FAILED}"
    lines = text.splitlines()
    if path.startswith("map"):  # numbers and fixed words only; an unresolved engine's answer ends with its store's path
        if not lines or not (lines[0] == "Prompt" or lines[0].startswith("{")):
            return _FAILED
        return "\n".join(line for line in lines if not line.startswith("store: "))
    if not lines or lines[0] != f"LCM {path}":
        return _FAILED
    kept = [_why(line) if line.startswith(_WHY) else _readable(line) for line in lines[1:]
            if line.partition(":")[0] in _SHARED_LINES[path] or (path == "doctor" and line.startswith(_WHY))]
    if "status: action-recommended" in kept:
        kept.append(_WHAT_TO_DO)
    if path == "doctor" and any(line.startswith("status: partial (schema checked,") for line in kept):
        totals = [line for line in kept if line.startswith("messages_total: ")]
        return "\n".join([lines[0], *totals, "Send the agent one message, then try again for the remaining checks."])
    return "\n".join([lines[0], *kept, *([_LEFT_OUT] if path == "doctor" else []), _SHORT])


def _readable(line: str) -> str:
    """A number that could not be read carries SQLite's own words; they stay out."""
    key, _, value = line.partition(": ")
    return f"{key}: could not be read" if value.startswith(("error: ", "(unavailable: ")) else line


def _why(line: str) -> str:
    """How often older messages left the view, and the reason as long as it is plain words: no number, no path.
    One counter for the whole store: it can tell of another chat, so the line says so."""
    counted, _, reason = line[2:].partition("; projected_count ")[0].partition("; last reason ")
    counted = counted.replace("survival_fit: ", "survival_fit (all chats in this store): ", 1)
    plain = re.fullmatch(r"[A-Za-z_:;,.'() -]+", reason)
    return f"{counted}; last reason {reason}" if plain else f"{counted}; the reason stands in the full answer"
