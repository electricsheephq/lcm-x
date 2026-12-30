"""Natural-time parsing for temporal rollup retrieval."""

from __future__ import annotations

import copy
import os
import re
import sqlite3
from calendar import monthrange
from contextlib import closing, nullcontext, suppress
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from pathlib import Path
from threading import RLock
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

from .config import lcm_env_get
from .sqlite_util import _is_sqlite_locked_error, _sqlite_savepoint, _temporary_sqlite_busy_timeout


@dataclass(frozen=True)
class CoverageNode:
    """A summary node's coverage span, for interval-aware rollup selection.

    ``source_node_ids`` are the *node* ids this node condenses (empty for
    message-sourced leaves); ``depth`` is its DAG depth. ``earliest_at`` /
    ``latest_at`` are its covered-span bounds (newest/oldest covered message
    timestamps), used to reason about which UTC days the node covers.
    """

    node_id: int
    depth: int
    source_node_ids: tuple[int, ...] = ()
    earliest_at: float | None = None
    latest_at: float | None = None


class CanonicalFrontierOverlapError(RuntimeError):
    """Raised when candidate lineages overlap without one containing the other."""


def load_source_lineage(
    connection: Any,
    root_node_ids: Sequence[int],
    *,
    limit: int,
    page_size: int | None = None,
) -> dict[int, tuple[int, ...]]:
    """Load lineage without leaking the TEMP-staging transaction to callers."""
    with _sqlite_savepoint(connection):
        return _load_source_lineage_staged(
            connection,
            root_node_ids,
            limit=limit,
            page_size=page_size,
        )


def _load_source_lineage_staged(
    connection: Any,
    root_node_ids: Sequence[int],
    *,
    limit: int,
    page_size: int | None = None,
) -> dict[int, tuple[int, ...]]:
    """Load a bounded transitive node-source graph for candidate roots.

    Intermediate ancestors may be outside a retrieval window or absent from an
    aggregate's selected source IDs. A fixed-size temp frontier walks only named
    node IDs, and every node/edge query has a SQL ``LIMIT``. This avoids the
    recursive-CTE trap where a final ``ORDER BY`` materializes a huge closure
    before an outer limit can apply.
    """
    roots = list(dict.fromkeys(int(node_id) for node_id in root_node_ids))
    if not roots:
        return {}
    work_limit = max(0, int(limit))
    if page_size is not None and page_size < 1:
        raise ValueError("lineage page_size must be positive")
    if len(roots) > work_limit:
        raise RuntimeError(f"source lineage exceeds bounded work limit ({limit})")

    connection.execute(
        "CREATE TEMP TABLE IF NOT EXISTS lcm_lineage_frontier "
        "(node_id INTEGER PRIMARY KEY) WITHOUT ROWID"
    )
    connection.execute(
        "CREATE TEMP TABLE IF NOT EXISTS lcm_lineage_seen "
        "(node_id INTEGER PRIMARY KEY) WITHOUT ROWID"
    )
    connection.execute(
        "CREATE TEMP TABLE IF NOT EXISTS lcm_lineage_current "
        "(node_id INTEGER PRIMARY KEY) WITHOUT ROWID"
    )
    for table in ("lcm_lineage_frontier", "lcm_lineage_seen", "lcm_lineage_current"):
        connection.execute(f"DELETE FROM temp.{table}")
    connection.executemany(
        "INSERT INTO temp.lcm_lineage_frontier(node_id) VALUES(?)",
        ((node_id,) for node_id in roots),
    )

    lineage: dict[int, tuple[int, ...]] = {}
    node_work = 0
    edge_work = 0
    try:
        while True:
            remaining = work_limit - node_work
            if remaining <= 0:
                pending = connection.execute(
                    "SELECT 1 FROM temp.lcm_lineage_frontier LIMIT 1"
                ).fetchone()
                if pending is not None:
                    raise RuntimeError(
                        f"source lineage exceeds bounded work limit ({limit})"
                    )
                break
            batch_size = min(256, remaining)
            rows = connection.execute(
                """
                SELECT frontier.node_id, node.source_type
                FROM temp.lcm_lineage_frontier frontier
                LEFT JOIN summary_nodes node ON node.node_id = frontier.node_id
                LIMIT ?
                """,
                (batch_size,),
            ).fetchall()
            if not rows:
                break

            current_ids = [int(row[0]) for row in rows]
            node_work += len(current_ids)
            connection.execute("DELETE FROM temp.lcm_lineage_current")
            connection.executemany(
                "INSERT INTO temp.lcm_lineage_current(node_id) VALUES(?)",
                ((node_id,) for node_id in current_ids),
            )
            connection.executemany(
                "DELETE FROM temp.lcm_lineage_frontier WHERE node_id=?",
                ((node_id,) for node_id in current_ids),
            )
            connection.executemany(
                "INSERT OR IGNORE INTO temp.lcm_lineage_seen(node_id) VALUES(?)",
                ((node_id,) for node_id in current_ids),
            )

            edge_budget = work_limit - edge_work
            if page_size is None:
                edge_rows = connection.execute(
                    """
                    SELECT parent.node_id, CAST(edge.value AS INTEGER)
                    FROM temp.lcm_lineage_current current
                    JOIN summary_nodes parent ON parent.node_id = current.node_id
                    JOIN json_each(parent.source_ids) edge
                    WHERE parent.source_type = 'nodes'
                    LIMIT ?
                    """,
                    (edge_budget + 1,),
                ).fetchall()
            else:
                edge_rows = []
                after = (float("-inf"), -1)
                while True:
                    remaining_edges = edge_budget - len(edge_rows)
                    page = connection.execute(
                        """
                        SELECT parent.node_id, CAST(edge.value AS INTEGER), COALESCE(edge.key, -1)
                        FROM temp.lcm_lineage_current current
                        JOIN summary_nodes parent ON parent.node_id = current.node_id
                        JOIN json_each(parent.source_ids) edge
                        WHERE parent.source_type = 'nodes'
                          AND (current.node_id, COALESCE(edge.key, -1)) > (?, ?)
                        ORDER BY current.node_id, COALESCE(edge.key, -1)
                        LIMIT ?
                        """,
                        (*after, min(page_size, remaining_edges) + 1),
                    ).fetchall()
                    if len(page) > remaining_edges:
                        raise RuntimeError(f"source lineage exceeds bounded work limit ({limit})")
                    edge_rows.extend((parent, source) for parent, source, _ in page[:page_size])
                    if len(page) <= page_size:
                        break
                    parent, _, index = page[page_size - 1]
                    after = (parent, index)
            if len(edge_rows) > edge_budget:
                raise RuntimeError(
                    f"source lineage exceeds bounded work limit ({limit})"
                )
            edge_work += len(edge_rows)

            sources_by_parent: dict[int, list[int]] = {
                node_id: [] for node_id, source_type in rows if source_type == "nodes"
            }
            for parent_id, source_id in edge_rows:
                sources_by_parent.setdefault(int(parent_id), []).append(int(source_id))
            for node_id, source_type in rows:
                if source_type is not None:
                    lineage[int(node_id)] = tuple(sources_by_parent.get(int(node_id), ()))

            if edge_rows:
                connection.executemany(
                    """
                    INSERT OR IGNORE INTO temp.lcm_lineage_frontier(node_id)
                    SELECT ?
                    WHERE NOT EXISTS(
                        SELECT 1 FROM temp.lcm_lineage_seen WHERE node_id=?
                    )
                    """,
                    ((int(source_id), int(source_id)) for _parent_id, source_id in edge_rows),
                )
    finally:
        for table in (
            "lcm_lineage_frontier",
            "lcm_lineage_seen",
            "lcm_lineage_current",
        ):
            connection.execute(f"DELETE FROM temp.{table}")
    return lineage


def canonical_frontier(
    nodes: Sequence[CoverageNode],
    *,
    source_lineage: Mapping[int, Sequence[int]] | None = None,
) -> list[CoverageNode]:
    """Return the canonical, order-independent covering set of ``nodes``.

    Every candidate is reduced to its transitive terminal-node lineage. Exact
    lineage duplicates collapse to one deterministic representative (greatest
    depth, then lowest node id), and a proper superset suppresses its subsets.
    Partial overlaps are ambiguous: keeping both double-consumes shared content,
    while dropping either loses unique content, so callers must defer/fail closed.

    Callers whose candidates can omit intermediate nodes supply the bounded
    ``source_lineage`` closure loaded by :func:`load_source_lineage`.
    """
    lineage = {
        int(node_id): tuple(int(source_id) for source_id in source_ids)
        for node_id, source_ids in (source_lineage or {}).items()
    }
    for node in nodes:
        lineage.setdefault(node.node_id, node.source_node_ids)

    leaf_memo: dict[int, frozenset[int]] = {}

    def terminal_lineage(node_id: int, active: set[int]) -> frozenset[int]:
        cached = leaf_memo.get(node_id)
        if cached is not None:
            return cached
        if node_id in active:
            raise CanonicalFrontierOverlapError(
                f"summary lineage cycle reaches node {node_id}"
            )
        source_ids = lineage.get(node_id, ())
        if not source_ids:
            leaves = frozenset((node_id,))
        else:
            active.add(node_id)
            try:
                leaves = frozenset(
                    leaf_id
                    for source_id in source_ids
                    for leaf_id in terminal_lineage(int(source_id), active)
                )
            finally:
                active.remove(node_id)
        leaf_memo[node_id] = leaves
        return leaves

    by_leaf_set: dict[frozenset[int], list[CoverageNode]] = {}
    for node in nodes:
        by_leaf_set.setdefault(terminal_lineage(node.node_id, set()), []).append(node)

    representatives = {
        leaf_set: min(group, key=lambda node: (-node.depth, node.node_id))
        for leaf_set, group in by_leaf_set.items()
    }
    by_size: dict[int, list[frozenset[int]]] = {}
    for leaf_set in representatives:
        by_size.setdefault(len(leaf_set), []).append(leaf_set)

    # Sort only distinct sizes. Their sum is bounded by the total leaf memberships.
    latest_by_leaf: dict[int, int] = {}
    selected_ids: set[int] = set()
    for size in sorted(by_size, reverse=True):
        for leaf_set in by_size[size]:
            node_id = representatives[leaf_set].node_id
            previous = latest_by_leaf.get(next(iter(leaf_set)))
            # In descending size order, each earlier overlapping set must contain
            # this set. Then all leaves share the same most recent set (or none).
            for leaf_id in leaf_set:
                if latest_by_leaf.get(leaf_id) != previous:
                    raise CanonicalFrontierOverlapError(
                        "summary lineages partially overlap without containment"
                    )
                latest_by_leaf[leaf_id] = node_id
            if previous is None:
                selected_ids.add(node_id)
    return [node for node in nodes if node.node_id in selected_ids]


@dataclass(frozen=True)
class RollupCalendar:
    """The days, weeks and months of rollups and ``lcm_recent``: UTC unless local days are on.

    Instants stay in UTC. Days are counted as dates, because a local day can last 23 or 25 hours.
    """

    name: str = "UTC"
    enabled: bool = False
    # The store's own zone this calendar was read from; empty when it comes from the settings.
    noted: str = field(default="", compare=False)

    @classmethod
    def from_config(cls, config):
        if not getattr(config, "local_days", False):
            return UTC_CALENDAR
        return cls(config.summary_time_zone, enabled=True)

    @property
    def unknown(self) -> str:
        """What to say when this machine does not know the store's own zone and counts in UTC; else empty."""
        return "" if self.noted in ("", self.name) else (
            f"This machine does not know {self.noted}, the time zone of the stored days. These are UTC days.")

    @property
    def zone(self) -> tzinfo:
        return timezone.utc if self.name == "UTC" else ZoneInfo(self.name)

    def bounds(self, kind: str, anchor: date) -> tuple[datetime, datetime]:
        """The UTC instants that start the period and the next one."""
        try:
            start, end = period_bounds(kind, anchor, self.zone)
            return start.astimezone(timezone.utc), end.astimezone(timezone.utc)
        except OverflowError as exc:  # A local midnight of year 1 or 9999 can lie outside the UTC range.
            raise ValueError("period is outside the supported date range") from exc

    def day(self, instant: datetime | float) -> date:
        """The date of an instant in this zone."""
        if isinstance(instant, datetime):
            return instant.astimezone(self.zone).date()
        return datetime.fromtimestamp(instant, self.zone).date()

    def has_day(self, day: date) -> bool:
        """False for a date the zone skipped, such as 30 December 2011 in Apia."""
        start, end = self.bounds("day", day)
        return start < end


UTC_CALENDAR = RollupCalendar()
ROLLUP_ZONE_KEY = "rollup_time_zone"
# Noted just before the rollup tables are first created: this store never had a
# rollup of the older form.
FIRST_LEVEL_STORE_KEY = "rollup_first_level_store"
# The store's own time zone. ROLLUP_ZONE_KEY says what its rollups were built for.
LOCAL_DAY_ZONE_KEY = "local_day_zone"
# Only in a store that existed before it got its own zone: when its rollups last moved there; empty before that.
# SET_MOVE at the end: a zone somebody set has had its one move without waiting.
DAY_MOVE_KEY, SET_MOVE = "local_day_move", "set"
# A period outside the automatic rebuild batch. It can be requested explicitly.
WAITS_FINGERPRINT = "waits:"
_UTC_NAMES = {"UTC", "UCT", "ZULU", "UNIVERSAL", "GREENWICH", "GMT", "GMT0", "GMT+0", "GMT-0"}
SET_ZONE_SOURCES = ("LCM_SUMMARY_TIME_ZONE", "Hermes' `timezone`")
# Stores this process has opened, and their zones then: a later open must not bring an old setting back.
_opened_stores: dict[str, str | None] = {}


def _stored_note(connection, key: str) -> str | None:
    try:
        row = connection.execute(
            "SELECT value FROM metadata WHERE key=?", (key,),
        ).fetchone()
    except sqlite3.OperationalError as exc:
        if str(exc) != "no such table: metadata":
            raise
        return None
    return row[0] if row else None


def stored_rollup_zone(connection) -> str | None:
    """The zone the store's rollups were built for; ``None`` means UTC days."""
    return _stored_note(connection, ROLLUP_ZONE_KEY)


def stored_day_zone(connection) -> str | None:
    """The store's own time zone; ``None`` for a store that keeps none."""
    return None if connection is None else _stored_note(connection, LOCAL_DAY_ZONE_KEY)


def stored_day_move(connection) -> str | None:
    """When this store moved to its own days by itself; empty if it has not yet, ``None`` if it never will."""
    return _stored_note(connection, DAY_MOVE_KEY)


def _machine_zone() -> str:
    """The name of the zone this process's clock runs in, or an empty string."""
    now = datetime.now(timezone.utc)
    for read in (lambda: os.environ["TZ"].removeprefix(":"), lambda: os.readlink("/etc/localtime").partition("zoneinfo/")[2]):
        with suppress(Exception):
            name = read()
            if now.astimezone(ZoneInfo(name)).utcoffset() == now.astimezone().utcoffset():
                return name
    return ""


def host_zone(config) -> tuple[str, str]:
    """The zone of Hermes' clock and its source; only the sources in ``SET_ZONE_SOURCES`` were set by somebody."""
    name, source = getattr(config, "summary_time_zone", "UTC"), SET_ZONE_SOURCES[0]
    if name == "UTC" and lcm_env_get("LCM_SUMMARY_TIME_ZONE", "").strip() != "UTC":  # Not set, or a wrong name.
        name = None
        with suppress(Exception):  # Hermes is not there, or an older one.
            import hermes_time
            name, source = getattr(hermes_time.get_timezone(), "key", None), SET_ZONE_SOURCES[1]
    if not name:
        name, source = _machine_zone() or "UTC", "this machine"
    return "UTC" if name.upper().removeprefix("ETC/") in _UTC_NAMES else name, source


def _own_zone(noted, config, path, *, new: bool) -> str | None:
    """The store's own zone once this process has opened the store.

    One that exists already gets a zone, too, unless somebody chose how its days are built.
    """
    moves = new or getattr(config, "rollup_from_first_level", False) is None
    if (getattr(config, "local_days", None) is not None or not getattr(config, "temporal_rollups_enabled", False)
            or (os.path.realpath(path) in _opened_stores if noted else not moves)):
        return noted
    zone, source = host_zone(config)
    if not new and not noted and zone == "UTC":
        return None  # The old store already has these days. Leave its texts and builder alone.
    return zone if not noted or source in SET_ZONE_SOURCES else noted


def note_day_zone(connection, config, path, *, new: bool) -> None:
    """Give a store its own zone; a zone somebody set moves a store that has one, once per process.

    The rollups of a store that existed before move in the first pass, and from then on a day is built from its own
    first-level summaries. Both notes are written together, so every text is written anew only once.
    """
    noted = stored_day_zone(connection)
    zone = _own_zone(noted, config, path, new=new)
    if zone != noted:
        # An empty store has nothing to move: its rollups count as built for its zone. No note there means UTC.
        notes = [(LOCAL_DAY_ZONE_KEY, zone), *([(ROLLUP_ZONE_KEY, zone)] if new and not noted and zone != "UTC" else ())]
        if not (new or noted):
            notes += [(FIRST_LEVEL_STORE_KEY, "1"), (DAY_MOVE_KEY, "")]
        elif (moved := stored_day_move(connection)) and not moved.endswith(SET_MOVE):
            notes.append((DAY_MOVE_KEY, SET_MOVE))  # The first zone somebody sets does not wait for the next day.
        wait = nullcontext() if new or noted else _temporary_sqlite_busy_timeout([connection], 1_000)
        try:
            with wait:
                if not (new or noted):
                    result = connection.execute(
                        "INSERT OR IGNORE INTO metadata(key, value) VALUES (?, ?)", notes[0],
                    )
                    if not result.rowcount:
                        _opened_stores[os.path.realpath(path)] = stored_day_zone(connection)
                        return
                    notes = notes[1:]
                connection.executemany("INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)", notes)
        except sqlite3.OperationalError as exc:
            if new or noted or not _is_sqlite_locked_error(exc):
                raise
            # Reads can already use the person's days. The next open retries the durable note.
            _opened_stores[os.path.realpath(path)] = zone
            return
    _opened_stores[os.path.realpath(path)] = zone


def _own_calendar(noted, config) -> RollupCalendar:
    if getattr(config, "local_days", None) is not None or not noted:
        return RollupCalendar.from_config(config)
    try:
        ZoneInfo(noted)
    except Exception:
        return RollupCalendar(enabled=True, noted=noted)
    return RollupCalendar(noted, noted != "UTC", noted)


def store_calendar(connection, config) -> RollupCalendar:
    """The days of this store: those of its own zone, unless ``local_days`` is set or it keeps no zone."""
    return _own_calendar(stored_day_zone(connection), config)


def engine_calendar(engine) -> RollupCalendar:
    """The days of the engine's store. Never waits: while the connection is busy, closed or broken, the last reading counts."""
    dag = getattr(engine, "_dag", None)
    connection, lock = getattr(dag, "connection", None), getattr(dag, "_db_lock", None) or RLock()
    if connection is not None and lock.acquire(timeout=0):
        try:
            engine._day_zone = stored_day_zone(connection)
        except sqlite3.Error:
            pass
        finally:
            lock.release()
    noted = getattr(engine, "_day_zone", None) or _opened_stores.get(os.path.realpath(getattr(dag, "db_path", "")))
    return _own_calendar(noted, getattr(engine, "_config", None))


def unopened_calendar(path, config, *, opens: bool = True) -> RollupCalendar:
    """The days a store will have once it is open, from a read-only look; without ``opens``, those it has now."""
    if getattr(config, "local_days", None) is None:
        with suppress(Exception):  # Then the text without local days, as ever.
            noted, new = None, str(path) != ":memory:" and not Path(path).exists()
            if not new:
                # The header probe retains a descriptor for life (#2232). This look must leave none on unload.
                target = Path(path).resolve()
                live = Path(f"{target}-wal").exists() and Path(f"{target}-shm").exists()
                still = "" if live or Path(f"{target}-journal").exists() else "&immutable=1"
                with closing(sqlite3.connect(f"{target.as_uri()}?mode=ro{still}", uri=True)) as conn:
                    noted = stored_day_zone(conn)
                    tables = {name for name, in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                    new = not tables or "lcm_rollups" not in tables and not conn.execute(
                        "SELECT 1 FROM messages LIMIT 1").fetchone()
            return _own_calendar(_own_zone(noted, config, path, new=new) if opens else noted, config)
    return RollupCalendar.from_config(config)


def resolve_first_level(connection, config):
    """The settings as they apply to this store; an unset ``rollup_from_first_level`` follows the store's note.

    A store without the rollup tables gets the note together with them, so it already counts as new.
    """
    if config.rollup_from_first_level is not None:
        return config
    config = copy.copy(config)
    config.rollup_from_first_level = _stored_note(connection, FIRST_LEVEL_STORE_KEY) is not None or not (
        connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='lcm_rollups'").fetchone())
    return config


@dataclass(frozen=True)
class RecentPeriodWindow:
    """A normalized UTC ``[start, end)`` retrieval window."""

    period: str
    start: datetime
    end: datetime
    rollup_kind: str
    subday: bool = False
    calendar: RollupCalendar = UTC_CALENDAR


def _utc_now(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    return now.astimezone(timezone.utc)


def _checked_date_add(value: date, days: int) -> date:
    try:
        return value + timedelta(days=days)
    except OverflowError as exc:
        raise ValueError("period is outside the supported date range") from exc


def period_bounds(kind: str, anchor: date, zone: tzinfo) -> tuple[datetime, datetime]:
    """Return consecutive local midnights bounding the anchored day, ISO week or month."""
    if kind == "day":
        start, days = anchor, 1
    elif kind == "week":
        start, days = _checked_date_add(anchor, -anchor.weekday()), 7
    elif kind == "month":
        start = anchor.replace(day=1)
        days = monthrange(start.year, start.month)[1]
    else:
        raise ValueError("period kind must be day, week or month")
    end = _checked_date_add(start, days)
    return datetime.combine(start, time.min, tzinfo=zone), datetime.combine(end, time.min, tzinfo=zone)


def parse_recent_period(
    period: str, *, now: datetime | None = None, calendar: RollupCalendar = UTC_CALENDAR,
) -> RecentPeriodWindow:
    """Parse an ``lcm_recent`` period into a deterministic UTC window."""
    if not isinstance(period, str) or not period.strip():
        raise ValueError("period is required")

    requested = " ".join(period.strip().lower().split())
    current = _utc_now(now)
    today = calendar.day(current)

    def anchored(kind: str, anchor: date) -> RecentPeriodWindow:
        start, end = calendar.bounds(kind, anchor)
        return RecentPeriodWindow(requested, start, end, kind, calendar=calendar)

    if requested == "today":
        return anchored("day", today)
    if requested == "yesterday":
        return anchored("day", _checked_date_add(today, -1))
    if requested in {"week", "month"}:
        return anchored(requested, today)

    date_match = re.fullmatch(r"date:(\d{4}-\d{2}-\d{2})", requested)
    if date_match:
        try:
            parsed_date = date.fromisoformat(date_match.group(1))
        except ValueError as exc:
            raise ValueError("period date must be a valid YYYY-MM-DD") from exc
        return anchored("day", parsed_date)

    month_match = re.fullmatch(r"month:(\d{4}-\d{2})", requested)
    if month_match:
        try:
            month = date.fromisoformat(f"{month_match.group(1)}-01")
        except ValueError as exc:
            raise ValueError("period month must be a valid YYYY-MM") from exc
        return anchored("month", month)

    week_match = re.fullmatch(r"week:(\d{4})-w(\d{2})", requested)
    if week_match:
        try:
            monday = date.fromisocalendar(int(week_match.group(1)), int(week_match.group(2)), 1)
        except ValueError as exc:
            raise ValueError("period week must be a valid ISO YYYY-Www") from exc
        start, end = calendar.bounds("week", monday)
        iso = monday.isocalendar()
        return RecentPeriodWindow(f"week:{iso.year:04d}-W{iso.week:02d}", start, end, "week", calendar=calendar)

    days_match = re.fullmatch(r"(\d+)d", requested)
    if days_match:
        days = int(days_match.group(1))
        if days <= 0:
            raise ValueError("day period must be at least 1d")
        start, _ = calendar.bounds("day", _checked_date_add(today, -(days - 1)))
        _, end = calendar.bounds("day", today)
        return RecentPeriodWindow(requested, start, end, "day", calendar=calendar)

    hours_match = re.fullmatch(r"last (\d+)h", requested)
    if hours_match:
        hours = int(hours_match.group(1))
        if hours <= 0:
            raise ValueError("hour period must be at least last 1h")
        try:
            start = current - timedelta(hours=hours)
        except OverflowError as exc:
            raise ValueError("hour period is outside the supported date range") from exc
        return RecentPeriodWindow(requested, start, current, "day", subday=True, calendar=calendar)

    raise ValueError(
        "period must be one of: today, yesterday, Nd, week, month, "
        "date:YYYY-MM-DD, month:YYYY-MM, week:YYYY-Www, last Nh"
    )
