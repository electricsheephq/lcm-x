"""Keep OpenAI's own compaction out of the chats LCM-X runs (#1068).

Hermes 1.0.3 and newer asks OpenAI, by default on the official Codex sign-in,
to compact the chat a little before LCM-X would. LCM-X then makes no summaries,
and its list loses rows that no summary holds. Hermes' public ``llm_request``
middleware lets a plugin change the outgoing request, so the one
``context_management`` entry that asks for this is taken out here.

Chats of another context engine, sub-agents and sessions LCM-X leaves alone
keep the entry, and so does everyone who wrote
``compression.codex_responses_native: true`` in Hermes' config.
"""

from __future__ import annotations

import logging
from typing import Any

from .engine_registry import resolve_active_lcm_engine
from .tokens import count_messages_tokens

logger = logging.getLogger(__name__)

SETTING = "compression.codex_responses_native"
SWITCH_OFF = f"set {SETTING}: false in Hermes' config.yaml and restart Hermes"
_COST = f"OpenAI compacts the chat before LCM-X does, and LCM-X makes almost no summaries; {SWITCH_OFF}"
_ROUTES = "a Codex sign-in, or an OpenAI key with GPT-5.6"  # where Hermes passes an explicit true on to OpenAI
ADVICE = f"with {_ROUTES}: {SWITCH_OFF}"
_KEPT_OUT = "kept out of the chats LCM-X runs"
_OFF = f"off by your own setting ({SETTING}: false)"
_ON = f"on by your own setting ({SETTING}: true). With {_ROUTES}, {_COST}"
_HOST_CANNOT = f"this Hermes cannot keep it out (no llm_request middleware). On a Codex sign-in {_COST}"

_registered: bool | None = None  # None: LCM-X did not become the context engine of this process
_warned: set[str] = set()


def _host_setting() -> str:
    """Hermes' own setting as ``on``, ``off`` or ``auto``; empty when the host has none or it cannot be read."""
    try:
        from hermes_cli import config as host_config

        load = getattr(host_config, "load_config_readonly", None) or host_config.load_config
        raw = load()["compression"]["codex_responses_native"]
    except Exception:
        return ""
    if isinstance(raw, str):  # same reading as Hermes' native_compaction_settings
        raw = raw.strip().lower()
        return "auto" if raw == "auto" else "on" if raw in {"1", "true", "yes", "on"} else "off"
    return "on" if isinstance(raw, int) and raw else "off"


def status() -> tuple[str, str]:
    """``(pass|warn, words)`` for `/lcm doctor` and the log; empty words when there is nothing to say."""
    setting = _host_setting()
    if _registered is None or not setting:
        return "pass", ""
    if setting == "off":
        return "pass", _OFF
    if setting == "on":
        return "warn", _ON
    return ("pass", _KEPT_OUT) if _registered else ("warn", _HOST_CANNOT)


def _warn_once() -> None:
    state, words = status()
    if state == "warn" and words not in _warned:
        _warned.add(words)
        logger.warning("OpenAI's own compaction: %s", words)


def _run_by_lcm(session_id: str, registry=None, scope=None) -> bool:
    """Whether LCM-X manages this chat's context (the test of the system-prompt section)."""
    engine = resolve_active_lcm_engine(
        session_id=session_id, registry=registry, scope_fn=scope,
        unloaded_hermes_home=scope.unloaded_home() if scope else "",
    ) if session_id else None
    return engine is not None and not engine._session_id_bypasses_lcm(
        session_id, platform=engine._lcm_session_last_platform.get(session_id, ""),
    )


def _is_item(entry: Any) -> bool:
    return isinstance(entry, dict) and entry.get("type") == "compaction"


def keep_native_compaction_out(
    request: Any = None, session_id: str = "", *, _registry=None, _scope=None, **_: Any,
) -> dict[str, Any] | None:
    """``llm_request`` middleware: the request without OpenAI's compaction, or None for no change. Never raises."""
    try:
        entries = request.get("context_management") if isinstance(request, dict) else None
        if not isinstance(entries, list):
            return None
        kept = [entry for entry in entries if not _is_item(entry)]
        if len(kept) == len(entries) or not _run_by_lcm(str(session_id or ""), _registry, _scope):
            return None
        if _host_setting() == "on":
            _warn_once()
            return None
        changed = {key: value for key, value in request.items() if key != "context_management"}
        if kept:
            changed["context_management"] = kept
        return {"request": changed, "source": "lcm-x", "reason": "LCM-X compacts this chat"}
    except Exception as exc:
        logger.debug("LCM-X left the request unchanged: %s", exc)
        return None


def _holds_item(row: Any) -> bool:
    items = row.get("codex_reasoning_items") if isinstance(row, dict) else None
    return isinstance(items, list) and any(_is_item(item) for item in items)


def holds_item(messages: Any) -> bool:
    """Whether the list holds an item of OpenAI's compaction: Hermes then sends almost nothing from before it."""
    return isinstance(messages, list) and any(_holds_item(row) for row in messages)


def behind_last_item(messages: Any) -> Any:
    """The messages the model surely reads: all, or with OpenAI's compaction those behind the row of its last item."""
    if not holds_item(messages):
        return messages
    return messages[max(at for at, row in enumerate(messages) if _holds_item(row)) + 1:]


def has_old_item(messages: Any) -> bool:
    """Whether the list still holds an item OpenAI made before LCM-X kept its compaction out."""
    return holds_item(messages) and _registered is True and _host_setting() in {"auto", ""}


def count_the_whole_list(engine: Any, messages: Any, args: tuple, kwargs: dict[str, Any]) -> tuple[bool, tuple]:
    """Before ``compress()``: whether this is an LCM-X chat with an old item, and its positional arguments. While it holds
    one, Hermes sends almost nothing from before the item and counts only what it sends, so the whole list decides here.
    Never raises."""
    try:
        if not has_old_item(messages) or engine._bypasses_lcm_context_management():
            return False, args
        if args and args[0]:
            args = (max(args[0], count_messages_tokens(messages)), *args[1:])
        elif kwargs.get("current_tokens"):
            kwargs["current_tokens"] = max(kwargs["current_tokens"], count_messages_tokens(messages))
        return True, args
    except Exception as exc:
        logger.debug("LCM-X could not count a chat with OpenAI's old item: %s", exc)
        return False, args


def summaries_replaced_it(engine: Any, messages: list[Any]) -> bool:
    """Whether every stored row that has no summary yet is in the list. While OpenAI compacted, rows left the list
    without a summary; until LCM-X has summarised them, only the old item still tells of them. In doubt the item stays:
    a list row counts for the one stored row it is matched to, so a row Hermes joined from two keeps the item.
    This holds an item only while its row is in the list: when a summary or the survival fit takes that row out, the
    item goes with it, covered or not."""
    try:
        shown = set(engine._get_store_id_map_for_messages(messages).values())
        waiting = engine._store.get_range(  # one more than the list could show is enough to know
            engine._session_id, start_id=int(engine._last_compacted_store_id or 0) + 1, limit=len(messages) + 1)
        return all(int(row["store_id"]) in shown for row in waiting)
    except Exception as exc:
        logger.debug("LCM-X keeps OpenAI's old item: %s", exc)
        return False


def without_old_items(messages: list[Any]) -> list[Any]:
    """The list without OpenAI's items; Hermes ignores them too when its setting is off. No given row is changed."""
    cleaned = []
    for row in messages:
        if _holds_item(row):
            row = dict(row)
            if others := [item for item in row.pop("codex_reasoning_items") if not _is_item(item)]:
                row["codex_reasoning_items"] = others
        cleaned.append(row)
    return cleaned


def register(ctx: Any, registry=None, scope=None) -> None:
    """Hook into Hermes' request middleware; without it, say once what the user can set."""
    global _registered
    _registered = False
    try:
        def middleware(request=None, session_id="", **_):
            return keep_native_compaction_out(request, session_id, _registry=registry, _scope=scope)

        ctx.register_middleware("llm_request", middleware)
        _registered = True
    except Exception as exc:
        logger.debug("LCM-X could not register the llm_request middleware: %s", exc)
    _warn_once()
