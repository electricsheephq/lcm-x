"""Time and source annotations for newly generated summaries."""

import json
import logging
import re
from datetime import datetime, timezone, tzinfo
from threading import Lock
from zoneinfo import ZoneInfo


Stamp = tuple[int | None, float | None, bool]

logger = logging.getLogger(__name__)
_warned_annotations: set[str] = set()
_warning_lock = Lock()


def warn_summary_annotation(operation: str, exc: Exception) -> None:
    with _warning_lock:
        if operation in _warned_annotations:
            return
        _warned_annotations.add(operation)
    logger.warning("LCM summary annotation fallback (%s): %s", operation, type(exc).__name__)


def best_row_time(saved: float | None, observed: float | None) -> tuple[float | None, bool]:
    """Prefer a plausible host time to the store's save time."""
    if saved is not None and observed is not None and 946684800 <= observed <= saved + 300:
        return observed, True
    return saved, False


def summary_zone(name: str) -> tzinfo:
    try:
        return timezone.utc if name == "UTC" else ZoneInfo(name)
    except Exception as exc:
        warn_summary_annotation("time zone", exc)
        return timezone.utc


def _summary_now() -> datetime:
    return datetime.now(timezone.utc)


def summary_policy_context(config, *, merge: bool) -> str:
    try:
        if not getattr(config, "summary_input_stamps", False):
            return ""
        name = getattr(config, "summary_time_zone", "UTC")
        zone = summary_zone(name)
        if zone is timezone.utc:
            name = "UTC"
        now = _summary_now().astimezone(zone)
        offset = now.strftime("%z")
        context = f"Now: {now:%Y-%m-%d %H:%M} ({name}, UTC{offset[:3]}:{offset[3:]})."
        if not merge:
            return (
                context + "\nEach message below starts with [time · #id · ROLE]. Times are in that time zone. "
                "A time marked ~ is when the message was saved; the message was written at or before it. "
                "When you write such a time, keep the ~ in front of it. "
                "Take times only from these brackets and from dates written in the content. Never invent a date."
            )
        if getattr(config, "summary_coverage_line", False):
            context += (
                '\nA source summary may begin with a line "Covers: ..." written by the system. '
                "Do not copy those lines; the system writes one for your summary."
            )
        return context
    except Exception as exc:
        warn_summary_annotation("date context", exc)
        return ""


def stamp_label(stamp: Stamp | None, zone: tzinfo) -> str:
    """Format the fields that precede a stamped role, including the separator."""
    if stamp is None:
        return ""
    store_id, epoch, exact = stamp
    fields = []
    if epoch is not None:
        try:
            local = datetime.fromtimestamp(epoch, zone)
            fields.append(f"{'' if exact else '~'}{local:%Y-%m-%d %H:%M}")
        except Exception as exc:
            warn_summary_annotation("stamp time", exc)
    if store_id is not None:
        fields.append(f"#{store_id}")
    return "".join(f"{field} · " for field in fields)


def message_stamps(conn, ids_by_message: dict[int, list[int]]) -> dict[int, Stamp]:
    """Read the dates for all attributed rows in one query."""
    source_ids = sorted({source_id for ids in ids_by_message.values() for source_id in ids})
    if not source_ids:
        return {}
    rows = conn.execute(
        _COVERAGE_ROWS_BY_ID, (json.dumps(source_ids),),
    )
    times = {source_id: best_row_time(saved, observed) for source_id, saved, observed in rows}
    return {
        identity: (min(ids), *min(
            (times[source_id] for source_id in ids if source_id in times and times[source_id][0] is not None),
            key=lambda stamp: (stamp[0], not stamp[1]), default=(None, False),
        ))
        for identity, ids in ids_by_message.items() if ids
    }


def _coverage_time(epoch: float, exact: bool, zone: tzinfo) -> str | None:
    try:
        local = datetime.fromtimestamp(epoch, zone)
        offset = local.strftime("%z")
        if offset == "+0000":
            suffix = "Z"
        else:
            suffix = offset[:3] if offset[3:5] == "00" else f"{offset[:3]}:{offset[3:5]}"
        return f"{'' if exact else '~'}{local:%Y-%m-%d %H:%M}{suffix}"
    except Exception as exc:
        warn_summary_annotation("coverage time", exc)
        return None


_COVERAGE_TIME = r"~?[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}(?:Z|[+-][0-9]{2}(?::[0-9]{2})?)"
_COVERAGE_LINE = re.compile(
    rf"Covers: (?:time unknown|{_COVERAGE_TIME} to {_COVERAGE_TIME}) \(#[0-9]+ to #[0-9]+\)\."
)
_COVERAGE_ROWS_BY_NODE = """
    WITH RECURSIVE sources(kind, id) AS (
        SELECT 'nodes', value FROM json_each(?)
        UNION
        SELECT n.source_type, CAST(j.value AS INTEGER)
        FROM sources s JOIN summary_nodes n ON s.kind = 'nodes' AND n.node_id = s.id
        JOIN json_each(CASE WHEN json_valid(n.source_ids) THEN n.source_ids ELSE '[]' END) j
    )
    SELECT m.store_id, m.timestamp, m.observed_at
    FROM sources s JOIN messages m ON s.kind = 'messages' AND m.store_id = s.id
"""
_COVERAGE_ROWS_BY_ID = """
    SELECT store_id, timestamp, observed_at FROM messages
    WHERE store_id IN (SELECT value FROM json_each(?))
"""


def with_coverage_line(conn, source_ids, source_type: str, summary: str, time_zone: str) -> str:
    """Replace the coverage line using durable raw rows under the new node."""
    query = _COVERAGE_ROWS_BY_NODE if source_type == "nodes" else _COVERAGE_ROWS_BY_ID
    low_id = high_id = None
    earliest = latest = None
    zone = summary_zone(time_zone)
    for store_id, saved, observed in conn.execute(query, (json.dumps(source_ids),)):
        low_id = store_id if low_id is None else min(low_id, store_id)
        high_id = store_id if high_id is None else max(high_id, store_id)
        epoch, exact = best_row_time(saved, observed)
        if epoch is None:
            continue
        first = earliest is None or (epoch, not exact) < (earliest[0], not earliest[1])
        last = latest is None or (epoch, exact) > latest[:2]
        if first or last:
            rendered = _coverage_time(epoch, exact, zone)
            if rendered is not None:
                if first:
                    earliest = (epoch, exact, rendered)
                if last:
                    latest = (epoch, exact, rendered)
    if low_id is None:
        return summary
    span = "time unknown"
    if earliest is not None:
        span = f"{earliest[2]} to {latest[2]}"
    lines = summary.splitlines(keepends=True)
    if source_type == "nodes":
        lines = [line for line in lines if not _COVERAGE_LINE.fullmatch(line.rstrip("\r\n"))]
    start = next((index for index, line in enumerate(lines) if not line.startswith("Covers:")), len(lines))
    return f"Covers: {span} (#{low_id} to #{high_id}).\n" + "".join(lines[start:])
