"""SQLite-backed storage for derived temporal summary rollups.

This module is intentionally not wired into the LCM engine yet. It provides
only the durable schema-facing operations used by later temporal-memory work.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator, NamedTuple, Optional, Sequence

from .db_bootstrap import (
    configure_connection,
    ensure_temporal_rollup_tables,
    held_checkpoint,
    mark_migration_step_complete,
    refuse_schema_version_too_new,
    run_versioned_migrations,
    verify_temporal_rollup_schema,
)
from .message_content import canonical_text
from .rollup_periods import (
    DAY_MOVE_KEY, FIRST_LEVEL_STORE_KEY, ROLLUP_ZONE_KEY, SET_MOVE, UTC_CALENDAR, WAITS_FINGERPRINT,
    RollupCalendar, note_day_zone, resolve_first_level, stored_day_move, stored_day_zone, stored_rollup_zone,
)
from .sqlite_session import ConnectionPolicy, open_connection
from .sqlite_util import _is_sqlite_locked_error, _sqlite_savepoint
from .store import register_session_purge

logger = logging.getLogger(__name__)

# How long a ``building`` row's lease is valid. A build that outlives its lease
# can be reclaimed to ``stale`` by a later maintenance pass; the generation
# compare-and-set in :meth:`RollupStore.mark_ready` still protects correctness
# if the original builder returns late, so a generous lease only costs a
# possible redundant rebuild, never a wrong publish. Two calls of a week or month
# (600 s each) or three of a day (300 s) fit into it; with fallback models a build can outlive it.
_BUILD_LEASE_SECONDS = 1500
# Store the one post-compaction retry alongside the opaque source digest.
CATCHUP_FINGERPRINT_PREFIX = "catchup:"
# A store that moves to its own days by itself does so once in this time: an older version beside it knows
# no such days and moves it back, and both would throw away each other's texts for ever.
DAY_MOVE_PAUSE = timedelta(hours=24)
_DAY_MOVE_OUTBOX_KEY = "local_day_move_outbox"
# So many days, weeks and months such a move writes anew by itself, in the whole store.
_DAY_MOVE_PERIODS = 45
_waits_logged: set[tuple[Path, str]] = set()
CATCHUP_FINGERPRINT_GLOB = CATCHUP_FINGERPRINT_PREFIX + "*"


def read_rollup_retry(error):
    header = (error or "").partition("\n")[0]
    return header.split()[1:] if header.startswith("rollup-retry ") else ("0", "", "")


@dataclass
class _RetryState:
    policy: str
    previous_error: str | None
    fingerprint: str = ""
    automatic: bool = True

    def encode(self, reason, generation, *, failed=False):
        if not (failed or self.fingerprint):
            return f"rollup-wait {generation} {self.policy}\n{reason}" if self.automatic else reason
        count, _, previous = read_rollup_retry(self.previous_error)
        fingerprint = f"{self.fingerprint or '-'}|{self.policy}"
        count = min(int(count) + 1, 6) if previous == fingerprint else 1
        due = datetime.now(timezone.utc) + timedelta(hours=min(2 ** (count - 1), 24))
        return f"rollup-retry {count} {due.isoformat()} {fingerprint}\n{reason}; next attempt {due.isoformat()}"


class RollupBuildToken(NamedTuple):
    """A build lease returned by :meth:`RollupStore.upsert_building`.

    ``generation`` is the row's optimistic-concurrency counter captured at build
    start; :meth:`RollupStore.mark_ready` publishes only if the row's generation
    still equals this token (a compare-and-set), so an invalidation that arrives
    mid-build supersedes the stale builder.
    """

    rollup_id: int
    generation: int
    nonce: str = ""
    summary: str | None = None
    token_count: int | None = None
    source_fingerprint: str | None = None
    retry: _RetryState | None = None
    # An automatic claim keeps the row as it found it, for release_claim.
    previous: tuple | None = None


class RollupStore:
    """SQLite-backed store for temporal rollups and their source nodes."""

    def __init__(self, db_path: str | Path, calendar: RollupCalendar = UTC_CALENDAR, *, moves_zone: bool = True, opening_config=None):
        self.db_path = Path(db_path)
        self.calendar = calendar
        # A follow-up opens its store with moves_zone off: on another zone's note it does nothing.
        self.moves_zone, self.zone_moved, self.zone_lost, self.noted = moves_zone, False, False, False
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: Optional[sqlite3.Connection] = None
        self._write_lock = threading.RLock()
        self.published_parents: set[tuple[str, str]] = set()
        self._init_db(opening_config)

    def _init_db(self, opening_config) -> None:
        open_connection(ConnectionPolicy(
            database=str(self.db_path),
            connect_kwargs=(("timeout", 5.0), ("check_same_thread", False), ("isolation_level", "IMMEDIATE")),
            before_row_factory=(refuse_schema_version_too_new, configure_connection),
            row_factory=sqlite3.Row,
            on_open=lambda conn: setattr(self, "_conn", conn),
            on_setup_error=None,
        ))
        run_versioned_migrations(self._conn)
        # The rollup tables are a lazy, opt-in feature: they are NOT part of the
        # core numeric schema_version (see db_bootstrap.run_versioned_migrations).
        # RollupStore is only constructed on the temporal_rollups_enabled path, so
        # creating them here keeps a disabled install at the base schema with no
        # rollup tables while still being idempotent under concurrent construction.
        new = not self._conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='lcm_rollups'").fetchone()
        if new:
            # First the note, then the table: a crash in between leaves a store that still counts as new.
            self._conn.execute(
                "INSERT OR IGNORE INTO metadata(key, value) VALUES (?, '1')", (FIRST_LEVEL_STORE_KEY,),
            )
        if opening_config is not None and str(self.db_path) != ":memory:":  # The engine opens the store for use.
            empty = new and not self._conn.execute("SELECT 1 FROM messages LIMIT 1").fetchone()
            note_day_zone(self._conn, opening_config, self.db_path, new=empty)
        self._conn.commit()
        ensure_temporal_rollup_tables(self._conn)
        # Do NOT trust the named marker alone: it can be present on a DB whose
        # tables were dropped or left partial by a crash mid-create. Verify the
        # required tables+indexes actually exist and re-ensure (idempotent
        # CREATE IF NOT EXISTS makes this safe) before recording the step, so a
        # stale marker can never mask a missing table (maintainer #387 A3).
        missing = verify_temporal_rollup_schema(self._conn)
        if missing:
            ensure_temporal_rollup_tables(self._conn)
            missing = verify_temporal_rollup_schema(self._conn)
            if missing:
                raise RuntimeError(
                    "temporal rollup schema incomplete after ensure: "
                    + ", ".join(missing)
                )
        # Write the marker only when missing: an unconditional UPSERT takes the
        # write lock on every start and can wait behind another writer (#622).
        if not self._conn.execute(
            "SELECT 1 FROM lcm_migration_state WHERE step_name = ?",
            ("temporal_rollups_v1",),
        ).fetchone():
            mark_migration_step_complete(self._conn, "temporal_rollups_v1")
        self._conn.commit()

    def resolve_first_level(self, config):
        """The settings as they apply to this store; an unset ``rollup_from_first_level`` follows the store's note."""
        return resolve_first_level(self._conn, config)

    @contextmanager
    def _write_transaction(self) -> Iterator[None]:
        try:
            with self._write_lock, self._conn:
                yield
        except sqlite3.Error as exc:
            if _is_sqlite_locked_error(exc):
                logger.warning("Temporal rollup write blocked by SQLite lock contention")
            raise

    @contextmanager
    def _zone_checked_write(self) -> Iterator[bool]:
        """A write transaction that reports whether the store's rollups are of this calendar."""
        with self._write_transaction():
            if not self._conn.in_transaction:
                # Take the writer before reading the zone note, so another
                # process cannot move the zone between this check and the write.
                self._conn.execute("BEGIN IMMEDIATE")
            matches = (stored_rollup_zone(self._conn) or "UTC") == self.calendar.name and not self._own_zone_differs()
            self.zone_lost |= not matches
            yield matches

    def _own_zone_differs(self) -> bool:
        # Another process gave the store another zone since this calendar was read, or this machine does not know it.
        own = self.calendar.noted
        return bool(own) and (own != self.calendar.name or stored_day_zone(self._conn) != own)

    def _calendar_settled(self, noted: str | None) -> bool:
        # No note means UTC days. A store gets a note only once local days are on.
        return ((noted or "UTC") == self.calendar.name and (noted is not None or not self.calendar.enabled)
                and not self._move_is_due())

    def _move_is_due(self) -> bool:
        """A store that had the person's days by the setting moves, too: its texts have the older form."""
        return self.calendar.noted and stored_day_move(self._conn) == ""

    def _move_waits(self, *, repair_clock: bool = False) -> bool:
        note = (stored_day_move(self._conn) or "") if self.calendar.noted else ""
        moved = note.removesuffix(SET_MOVE)
        if not moved:
            return False
        now, since = datetime.now(timezone.utc), datetime.fromisoformat(moved)
        if since > now:
            if not repair_clock:
                return False  # Recheck and anchor the wait under the writer lock.
            moved = now.isoformat()
            suffix = SET_MOVE if note.endswith(SET_MOVE) else ""
            self._conn.execute("UPDATE metadata SET value=? WHERE key=?", (moved + suffix, DAY_MOVE_KEY))
            since = now
        if now - since >= DAY_MOVE_PAUSE:
            return False
        if (self.db_path, moved) not in _waits_logged:
            _waits_logged.add((self.db_path, moved))
            logger.warning("LCM day texts stay in days of another zone for up to 24 hours after their last move (%s): an older "
                           "LCM-X or another setting uses this store, too. Restart every Hermes process of this profile.", moved)
        return True

    def reconcile_calendar(self) -> bool:
        """Move the store's rollups to this calendar; report whether the store has a zone note."""
        noted = stored_rollup_zone(self._conn)
        self.noted = noted is not None
        if self._calendar_settled(noted) or not self.moves_zone or self._move_waits():
            self.zone_lost |= not self._calendar_settled(noted)
            return noted is not None
        with self._write_transaction():
            self._conn.execute("BEGIN IMMEDIATE")
            noted = stored_rollup_zone(self._conn)
            if self._calendar_settled(noted) or self._own_zone_differs() or self._move_waits(repair_clock=True):
                self.zone_lost |= not self._calendar_settled(noted)
                return noted is not None
            old = noted or "UTC"
            if old != self.calendar.name or self._move_is_due():
                moves = stored_day_move(self._conn) is not None
                self._reset_calendar_rows(RollupCalendar(old), park=moves)
                self.zone_moved = True
                if moves:
                    self._limit_move()
                if moves and self.calendar.noted:
                    self._conn.execute("UPDATE metadata SET value=? || CASE WHEN value LIKE '%set' THEN 'set' ELSE '' END "
                                       "WHERE key=?", (self._now(), DAY_MOVE_KEY))
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
                (ROLLUP_ZONE_KEY, self.calendar.name),
            )
        if old != self.calendar.name:
            logger.warning(
                "Temporal rollups move from time zone %s to %s and rebuild; one store has one zone",
                old, self.calendar.name,
            )
        return True

    def _reset_calendar_rows(self, previous: RollupCalendar, *, park: bool = False) -> None:
        conn = self._conn
        stamped = all(
            any(row[1] == "access_scope" for row in conn.execute(f"PRAGMA table_info({table})"))
            for table in ("lcm_rollups", "lcm_rollup_state", "messages", "summary_nodes")
        )
        if stamped:
            # Removing empty periods later must not change who owns a session.
            # Note each owner that only the session's rollups carry.
            conn.execute("""
                INSERT OR IGNORE INTO lcm_rollup_state(period_kind, scope, access_scope)
                SELECT 'owner:' || r.access_scope, r.scope, r.access_scope
                FROM (SELECT DISTINCT scope, access_scope FROM lcm_rollups WHERE access_scope IS NOT NULL) r
                WHERE NOT EXISTS (SELECT 1 FROM messages m
                    WHERE m.session_id = r.scope AND m.access_scope = r.access_scope)
                AND NOT EXISTS (SELECT 1 FROM summary_nodes n
                    WHERE n.session_id = r.scope AND n.access_scope = r.access_scope)
            """)
        # Reset in place: a row can be a session's only owner record. The new
        # generation and the cleared lease stop a build under way from publishing.
        conn.execute("""
            UPDATE lcm_rollups SET status='stale', generation=generation+1, lease_expires_at=NULL,
                lease_nonce='', source_fingerprint=?, error=NULL, failed_at=NULL, built_at=NULL
        """, (WAITS_FINGERPRINT if park else None,))
        # A half-drained invalidation resumes at a date of the old zone; start it again.
        conn.execute("UPDATE lcm_rollup_invalidations SET next_day=NULL WHERE next_day IS NOT NULL")
        try:
            previous.zone
        except (KeyError, ValueError):
            previous = None  # A zone this machine does not know: seed the old date and two on either side.
        owners = ", access_scope" if stamped else ""
        insert = ("INSERT OR IGNORE INTO lcm_rollups(period_kind, period_start, scope, status, source_fingerprint"
                  f"{owners}) VALUES (?, ?, ?, 'stale', ?{', ?' if stamped else ''})")
        fingerprint = WAITS_FINGERPRINT if park else None
        # Content on an old day can fall on other dates in the new zone, and
        # so in other weeks and months. Seed every new day the old window touches.
        for key, scope, *owner in conn.execute(
            f"SELECT period_start, scope{owners} FROM lcm_rollups WHERE period_kind='day'"
        ).fetchall():
            try:
                old, day = date.fromisoformat(key), timedelta(days=2)
                start, end = previous.bounds("day", old) if previous else (
                    self.calendar.bounds("day", old - day)[0], self.calendar.bounds("day", old + day)[1])
            except (ValueError, OverflowError):
                continue
            if start == end:
                continue
            current, last = self.calendar.day(start), self.calendar.day(end - timedelta(microseconds=1))
            while current <= last:
                if self.calendar.has_day(current):
                    conn.executemany(insert, (
                        (kind, period_start, scope, fingerprint, *owner)
                        for kind, period_start in zip(("day", "week", "month"), self._period_starts_for_day(current))
                    ))
                current += timedelta(days=1)

    def _limit_move(self) -> None:
        """Queue at most 45 periods across the store, counting each day's parents."""
        conn, keep, queued = self._conn, set(), set()
        # A day that so far stands only in the queue of changes has no row yet. In a chat with day texts it counts, too;
        # a finished chat that never had any gets none here, so it must not take the place of others.
        # Leave a 1-day margin inside UTC datetime bounds so far-offset local zones cannot overflow.
        min_ts, max_ts = -62_135_596_800.0 + 86_400.0, 253_402_300_800.0 - 86_400.0
        # Filter out-of-range and non-numeric endpoints in SQL so bad rows cannot fill LIMIT 256.
        for scope, first, last in conn.execute(
            "SELECT scope, MIN(covered_start, covered_end), MAX(covered_start, covered_end) FROM lcm_rollup_invalidations "
            "WHERE scope IN (SELECT scope FROM lcm_rollups WHERE summary <> '') "
            "AND typeof(covered_start) IN ('integer', 'real') AND typeof(covered_end) IN ('integer', 'real') "
            "AND covered_start >= ? AND covered_start < ? AND covered_end >= ? AND covered_end < ? "
            "ORDER BY 3 DESC LIMIT 256",
            (min_ts, max_ts, min_ts, max_ts),
        ).fetchall():
            try:
                day, first = self.calendar.day(float(last)), self.calendar.day(float(first))
            except (ValueError, OverflowError, OSError):
                logger.warning("Skipping rollup invalidation outside the supported date range for scope %s", scope)
                continue
            while day >= first and len(queued) < _DAY_MOVE_PERIODS:
                queued.add((day, scope))
                if day == date.min:
                    break
                day -= timedelta(days=1)
        conn.executemany(
            "INSERT OR IGNORE INTO lcm_rollups(period_kind, period_start, scope, status, source_fingerprint) "
            "VALUES (?, ?, ?, 'stale', ?)", (
                (kind, start, scope, WAITS_FINGERPRINT) for day, scope in queued
                for kind, start in zip(("day", "week", "month"), self._period_starts_for_day(day))),
        )
        rows = conn.execute("""
            SELECT period_start, scope FROM lcm_rollups
            WHERE period_kind='day' ORDER BY period_start DESC, scope
        """)
        for day, scope in rows:
            periods = set(zip(("day", "week", "month"), self._period_starts_for_day(day), (scope,) * 3))
            if len(keep | periods) <= _DAY_MOVE_PERIODS:
                keep.update(periods)
            if len(keep) == _DAY_MOVE_PERIODS:
                break
        rows.close()
        self._release_waiting(sorted(keep))
        conn.execute(
            "INSERT OR REPLACE INTO metadata(key, value) "
            "SELECT ?, COALESCE(MAX(event_id), 0) FROM lcm_rollup_invalidations", (_DAY_MOVE_OUTBOX_KEY,),
        )

    def _release_waiting(self, targets: Sequence[tuple[str, str, str]]) -> None:
        self._conn.executemany(
            "UPDATE lcm_rollups SET source_fingerprint=NULL WHERE period_kind=? AND period_start=? "
            "AND scope=? AND source_fingerprint=?", ((*target, WAITS_FINGERPRINT) for target in targets),
        )

    def end_wait(self, kind: str, start: str, scope: str) -> None:
        """A question requested this period. Its parents can build once their inputs exist."""
        with self._zone_checked_write() as matches:
            if matches:
                self._release_waiting(self._expand_stale_targets([(kind, start, scope)]))

    @property
    def connection(self) -> sqlite3.Connection | None:
        """The live connection for read-only diagnostics, or ``None`` after close."""
        return getattr(self, "_conn", None)

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _lease_deadline() -> str:
        return (
            datetime.now(timezone.utc) + timedelta(seconds=_BUILD_LEASE_SECONDS)
        ).isoformat()

    def _row_to_rollup(
        self, row: sqlite3.Row | None, *, page_size: int | None = None,
    ) -> dict[str, object] | None:
        if row is None:
            return None
        rollup_id = int(row["rollup_id"])
        if page_size is None:
            source_rows = self._conn.execute(
                "SELECT node_id FROM lcm_rollup_sources WHERE rollup_id = ? ORDER BY node_id",
                (rollup_id,),
            ).fetchall()
        else:
            # get_rollup holds the lock and snapshot from before the parent SELECT.
            if page_size < 1:
                raise ValueError("rollup page_size must be positive")
            source_rows = []
            after = float("-inf")
            while True:
                page = self._conn.execute(
                    "SELECT node_id FROM lcm_rollup_sources WHERE rollup_id = ? AND node_id > ? "
                    "ORDER BY node_id LIMIT ?",
                    (rollup_id, after, page_size),
                ).fetchall()
                source_rows.extend(page)
                if len(page) < page_size:
                    break
                after = page[-1]["node_id"]
        return {
            "rollup_id": rollup_id,
            "period_kind": row["period_kind"],
            "period_start": row["period_start"],
            "scope": row["scope"],
            "summary": row["summary"],
            "token_count": row["token_count"],
            "status": row["status"],
            "built_at": row["built_at"],
            "source_fingerprint": (row["source_fingerprint"] or "").removeprefix(CATCHUP_FINGERPRINT_PREFIX) or None,
            "error": row["error"],
            "generation": int(row["generation"] or 0),
            "source_node_ids": [int(source_row["node_id"]) for source_row in source_rows],
        }

    def get_rollup(
        self,
        period_kind: str,
        period_start: str,
        scope: str,
        *,
        page_size: int | None = None,
    ) -> dict[str, object] | None:
        with ExitStack() as stack:
            if page_size is not None:
                stack.enter_context(self._write_lock)
                stack.enter_context(_sqlite_savepoint(self._conn))
            row = self._conn.execute(
                """
                SELECT *
                FROM lcm_rollups
                WHERE period_kind = ? AND period_start = ? AND scope = ?
                """,
                (period_kind, period_start, scope),
            ).fetchone()
            if page_size is None:
                return self._row_to_rollup(row)
            return self._row_to_rollup(row, page_size=page_size)

    def upsert_building(
        self, period_kind: str, period_start: str, scope: str, *,
        attempt_cutoff: str | None = None,
        catchup: bool = False,
        retry_policy: str = "",
    ) -> RollupBuildToken | None:
        """Claim a build lease, returning the row id and its NEW generation.

        The claim is itself a compare-and-set: re-claiming an existing row
        advances ``generation`` so two builders racing the same period get
        DISTINCT tokens and only the latest claimant's :meth:`mark_ready` /
        :meth:`mark_failed` succeeds (an older claimant is superseded). A fresh
        row starts at generation 0 (no prior claimant to race). A
        ``lease_expires_at`` is stamped so a crashed builder's row can later be
        reclaimed by :meth:`reclaim_stale_building`.

        Automatic claims supply a cutoff. A regular claim reserves one
        post-compaction retry if later publication stales it inside the
        cooldown. The operator claims without a cutoff.

        The claim keeps the published text, fingerprint and lineage. The prior
        lineage stays queryable until :meth:`mark_ready` swaps it
        (sources-replace + ``status = 'ready'`` in one transaction). Clearing at
        claim once opened a purge/deletion race: the purge-by-node path (since removed) queried
        the affected rollups, found ZERO sources (lineage already cleared) and so
        did not re-stale, letting the in-flight build publish deleted-node
        content as ``ready`` (maintainer #387 A2).
        """
        with self._zone_checked_write() as matches:
            if not matches:
                return None
            previous = self._conn.execute(
                "SELECT status, built_at, failed_at, error, source_fingerprint FROM lcm_rollups "
                "WHERE period_kind=? AND period_start=? AND scope=?",
                (period_kind, period_start, scope),
            ).fetchone() if attempt_cutoff is not None else None
            claim = self._conn.execute(
                """
                INSERT INTO lcm_rollups(
                    period_kind, period_start, scope, status, built_at,
                    lease_expires_at, lease_nonce
                )
                VALUES(?, ?, ?, 'building', ?, ?, ?)
                ON CONFLICT(period_kind, period_start, scope) DO UPDATE SET
                    status = 'building',
                    generation = lcm_rollups.generation + 1,
                    built_at = excluded.built_at,
                    lease_expires_at = excluded.lease_expires_at,
                    lease_nonce = excluded.lease_nonce,
                    failed_at = NULL,
                    error = NULL
                WHERE ? IS NULL OR (
                    lcm_rollups.status IN ('stale', 'failed')
                    AND (
                        (? = 0 AND (lcm_rollups.built_at IS NULL OR lcm_rollups.built_at <= ?))
                        OR (? AND lcm_rollups.status = 'stale' AND lcm_rollups.failed_at IS NULL
                            AND lcm_rollups.built_at > ? AND lcm_rollups.source_fingerprint GLOB ?)
                    )
                )
                """,
                (
                    period_kind, period_start, scope, self._now(),
                    self._lease_deadline(), uuid.uuid4().hex,
                    attempt_cutoff, catchup, attempt_cutoff,
                    catchup, attempt_cutoff, CATCHUP_FINGERPRINT_GLOB,
                ),
            )
            if claim.rowcount == 0:
                return None
            row = self._conn.execute(
                """
                SELECT rollup_id, generation, lease_nonce, summary, token_count,
                       source_fingerprint
                FROM lcm_rollups
                WHERE period_kind = ? AND period_start = ? AND scope = ?
                """,
                (period_kind, period_start, scope),
            ).fetchone()
            rollup_id = int(row["rollup_id"])
            digest = (row["source_fingerprint"] or "").removeprefix(CATCHUP_FINGERPRINT_PREFIX)
            catchup_available = attempt_cutoff is not None and not catchup
            fingerprint = CATCHUP_FINGERPRINT_PREFIX + digest if catchup_available else (digest or None)
            # Consume an early retry in the transaction that takes the lease.
            if fingerprint != row["source_fingerprint"]:
                self._conn.execute(
                    "UPDATE lcm_rollups SET source_fingerprint = ? WHERE rollup_id = ?",
                    (fingerprint, rollup_id),
                )
        return RollupBuildToken(
            rollup_id, int(row["generation"] or 0), str(row["lease_nonce"] or ""),
            row["summary"], row["token_count"], digest or None,
            _RetryState(retry_policy, previous["error"] if previous else None, automatic=attempt_cutoff is not None)
            if retry_policy else None,
            tuple(previous) if previous else None,
        )

    def release_claim(self, token: RollupBuildToken) -> bool:
        """Give an owned automatic claim back as it was found: no attempt, cooldown, retry count or parking."""
        with self._write_transaction():
            cur = self._conn.execute(
                """
                UPDATE lcm_rollups
                SET status = ?, built_at = ?, failed_at = ?, error = ?, source_fingerprint = ?,
                    lease_expires_at = NULL, lease_nonce = ''
                WHERE rollup_id = ? AND generation = ? AND lease_nonce = ?
                  AND status = 'building'
                """,
                (
                    *(token.previous or ("stale", None, None, None, None)),
                    int(token.rollup_id), int(token.generation), str(token.nonce),
                ),
            )
        return int(cur.rowcount or 0) > 0

    def mark_ready(
        self,
        token: RollupBuildToken,
        summary: str,
        token_count: int,
        source_node_ids: Sequence[int],
        fingerprint: str,
        *,
        validate=None,
        parents: Sequence[tuple[str, str]] = (),
    ) -> bool:
        """Publish a completed build iff it was not superseded.

        Returns ``True`` when the row is published, or ``False`` when the build
        was superseded (an invalidation advanced the row's generation past the
        token, or the row was reclaimed) — in which case the newer state is left
        untouched. Raises ``ValueError`` only for a genuinely unknown rollup id.

        The compare-and-set also requires ``status = 'building'``: once a row has
        left ``building`` (published ``ready``, or reclaimed to ``stale``) no
        token-holder may transition it, even at the captured generation
        (maintainer #387 A1). ``mark_ready`` does not itself advance
        ``generation``, so the status clause is what stops a late ``mark_failed``
        from the same token flipping a just-published row.
        """
        unique_source_ids = list(dict.fromkeys(int(node_id) for node_id in source_node_ids))
        with self._write_transaction():
            # Reserve the main database writer before source validation opens a
            # read snapshot. A deferred read-to-write upgrade can skip the busy timeout.
            self._conn.execute("BEGIN IMMEDIATE")
            # A change of zone has already advanced this row's generation; the note is a second check.
            if (stored_rollup_zone(self._conn) or "UTC") != self.calendar.name:
                return False
            owned = self._conn.execute(
                """
                SELECT period_kind, period_start, scope FROM lcm_rollups
                WHERE rollup_id = ? AND generation = ? AND lease_nonce = ?
                  AND status = 'building'
                """,
                (int(token.rollup_id), int(token.generation), str(token.nonce)),
            ).fetchone()
            if owned is None:
                exists = self._conn.execute(
                    "SELECT 1 FROM lcm_rollups WHERE rollup_id = ?",
                    (int(token.rollup_id),),
                ).fetchone()
                if exists is None:
                    raise ValueError(f"unknown rollup_id: {token.rollup_id}")
                return False

            start_day = date.fromisoformat(str(owned["period_start"]))
            if str(owned["period_kind"]) == "day":
                end_day = start_day
            elif str(owned["period_kind"]) == "week":
                end_day = start_day + timedelta(days=6)
            else:
                next_month = (
                    start_day.replace(year=start_day.year + 1, month=1, day=1)
                    if start_day.month == 12
                    else start_day.replace(month=start_day.month + 1, day=1)
                )
                end_day = next_month - timedelta(days=1)
            window_start = datetime.combine(
                start_day, datetime.min.time(), tzinfo=self.calendar.zone
            ).timestamp()
            window_end = datetime.combine(
                end_day + timedelta(days=1), datetime.min.time(), tzinfo=self.calendar.zone
            ).timestamp()
            pending_mutation = self._conn.execute(
                """
                SELECT 1 FROM lcm_rollup_invalidations
                WHERE scope = ?
                  AND covered_start < ?
                  AND covered_end >= ?
                LIMIT 1
                """,
                (str(owned["scope"]), window_end, window_start),
            ).fetchone()
            if pending_mutation is not None:
                self._conn.execute(
                    """
                    UPDATE lcm_rollups
                    SET status='stale', generation=generation + 1,
                        error='source mutation pending', lease_expires_at=NULL,
                        lease_nonce=''
                    WHERE rollup_id=? AND generation=? AND lease_nonce=?
                      AND status='building'
                    """,
                    (
                        int(token.rollup_id), int(token.generation),
                        str(token.nonce),
                    ),
                )
                return False

            if validate is not None and not validate(self._conn):
                self.defer_incomplete(token, "incomplete: input changed during build")
                return False

            # A first build has no prior lcm_rollup_sources lineage for deletion
            # invalidation to find. Validate the proposed source snapshot in the
            # publication transaction itself so a deleted source can never be
            # committed as ready.
            has_summary_nodes = self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='summary_nodes'"
            ).fetchone()
            if unique_source_ids and has_summary_nodes is not None:
                self._conn.execute(
                    "CREATE TEMP TABLE IF NOT EXISTS lcm_rollup_publish_sources "
                    "(node_id INTEGER PRIMARY KEY) WITHOUT ROWID"
                )
                self._conn.execute("DELETE FROM temp.lcm_rollup_publish_sources")
                self._conn.executemany(
                    "INSERT INTO temp.lcm_rollup_publish_sources(node_id) VALUES(?)",
                    ((node_id,) for node_id in unique_source_ids),
                )
                missing = self._conn.execute(
                    """
                    SELECT 1
                    FROM temp.lcm_rollup_publish_sources proposed
                    LEFT JOIN summary_nodes node ON node.node_id = proposed.node_id
                    WHERE node.node_id IS NULL
                    LIMIT 1
                    """
                ).fetchone()
                if missing is not None:
                    self._conn.execute(
                        """
                        UPDATE lcm_rollups
                        SET status='stale', generation=generation + 1,
                            error='source changed during build',
                            lease_expires_at=NULL, lease_nonce=''
                        WHERE rollup_id=? AND generation=? AND lease_nonce=?
                          AND status='building'
                        """,
                        (
                            int(token.rollup_id), int(token.generation),
                            str(token.nonce),
                        ),
                    )
                    return False
            cur = self._conn.execute(
                """
                UPDATE lcm_rollups
                SET summary = ?, token_count = ?, status = 'ready', built_at = ?,
                    source_fingerprint = CASE WHEN source_fingerprint GLOB ? THEN ? ELSE ? END,
                    error = NULL, failed_at = NULL,
                    lease_expires_at = NULL, lease_nonce = ''
                WHERE rollup_id = ? AND generation = ? AND lease_nonce = ?
                  AND status = 'building'
                """,
                (
                    canonical_text(summary),
                    int(token_count),
                    self._now(),
                    CATCHUP_FINGERPRINT_GLOB, CATCHUP_FINGERPRINT_PREFIX + fingerprint, fingerprint,
                    int(token.rollup_id),
                    int(token.generation),
                    str(token.nonce),
                ),
            )
            if cur.rowcount == 0:
                exists = self._conn.execute(
                    "SELECT 1 FROM lcm_rollups WHERE rollup_id = ?",
                    (int(token.rollup_id),),
                ).fetchone()
                if exists is None:
                    raise ValueError(f"unknown rollup_id: {token.rollup_id}")
                # Superseded by a newer generation: discard this build's result.
                return False
            self._conn.execute(
                "DELETE FROM lcm_rollup_sources WHERE rollup_id = ?",
                (int(token.rollup_id),),
            )
            self._conn.executemany(
                "INSERT INTO lcm_rollup_sources(rollup_id, node_id) VALUES(?, ?)",
                ((int(token.rollup_id), node_id) for node_id in unique_source_ids),
            )
            if parents:
                self._conn.executemany(
                    """
                    INSERT INTO lcm_rollups(period_kind, period_start, scope, status)
                    VALUES (?, ?, ?, 'stale')
                    ON CONFLICT(period_kind, period_start, scope) DO UPDATE SET
                        status='stale', generation=lcm_rollups.generation + 1,
                        lease_expires_at=NULL, lease_nonce=''
                    """,
                    ((kind, start, owned["scope"]) for kind, start in parents),
                )
                self.published_parents.update(parents)
        return True

    def mark_failed(self, token: RollupBuildToken, error: str) -> bool:
        """Record a build failure only while the caller owns the build lease."""
        if token.retry:
            error = token.retry.encode(error, token.generation, failed=True)
        with self._write_transaction():
            now = self._now()
            cur = self._conn.execute(
                """
                UPDATE lcm_rollups
                SET status = 'failed', error = ?, failed_at = ?,
                    lease_expires_at = NULL, lease_nonce = ''
                WHERE rollup_id = ? AND generation = ? AND lease_nonce = ?
                  AND status = 'building'
                """,
                (
                    canonical_text(error), now, int(token.rollup_id), int(token.generation),
                    str(token.nonce),
                ),
            )
        return int(cur.rowcount or 0) > 0

    @staticmethod
    def _period_starts_for_day(day: date | str) -> tuple[str, str, str]:
        if isinstance(day, datetime):
            parsed = day.date()
        elif isinstance(day, date):
            parsed = day
        else:
            parsed = date.fromisoformat(str(day))
        week_start = parsed - timedelta(days=parsed.weekday())
        month_start = parsed.replace(day=1)
        return parsed.isoformat(), week_start.isoformat(), month_start.isoformat()

    def mark_stale_for_day(self, day: date | str, scope: str) -> int:
        """Invalidate a day and its containing week + month.

        Every invalidation advances ``generation`` (regardless of the prior
        status) so a build that is in flight for any of these periods is
        superseded and its late ``mark_ready`` becomes a no-op. Rows that do not
        yet exist are seeded as ``stale`` so maintenance builds them.
        """
        day_start, week_start, month_start = self._period_starts_for_day(day)
        with self._write_transaction():
            cur = self._conn.execute(
                """
                INSERT INTO lcm_rollups(period_kind, period_start, scope, status)
                VALUES
                    ('day', ?, ?, 'stale'),
                    ('week', ?, ?, 'stale'),
                    ('month', ?, ?, 'stale')
                ON CONFLICT(period_kind, period_start, scope) DO UPDATE SET
                    status = 'stale',
                    generation = lcm_rollups.generation + 1,
                    lease_expires_at = NULL,
                    lease_nonce = ''
                """,
                (day_start, scope, week_start, scope, month_start, scope),
            )
        return int(cur.rowcount or 0)

    def stale_aggregates_for_day(self, day: date | str, scope: str) -> int:
        """Invalidate only the week + month containing ``day`` (not the day).

        Called after a daily rollup is (re)built so its containing aggregates,
        which may have published against the previous daily, are rebuilt from the
        new daily. Advances ``generation`` so an in-flight aggregate build is
        superseded.
        """
        _day_start, week_start, month_start = self._period_starts_for_day(day)
        with self._write_transaction():
            cur = self._conn.execute(
                """
                INSERT INTO lcm_rollups(period_kind, period_start, scope, status)
                VALUES
                    ('week', ?, ?, 'stale'),
                    ('month', ?, ?, 'stale')
                ON CONFLICT(period_kind, period_start, scope) DO UPDATE SET
                    status = 'stale',
                    generation = lcm_rollups.generation + 1,
                    lease_expires_at = NULL,
                    lease_nonce = ''
                """,
                (week_start, scope, month_start, scope),
            )
        return int(cur.rowcount or 0)

    @classmethod
    def _expand_stale_targets(
        cls, targets: Sequence[tuple[str, str, str]]
    ) -> list[tuple[str, str, str]]:
        expanded: list[tuple[str, str, str]] = []
        seen: set[tuple[str, str, str]] = set()
        for kind, start, scope in targets:
            values = [(str(kind), str(start), str(scope))]
            if kind == "day":
                _day, week, month = cls._period_starts_for_day(start)
                values.extend(
                    [("week", week, str(scope)), ("month", month, str(scope))]
                )
            for value in values:
                if value not in seen:
                    seen.add(value)
                    expanded.append(value)
        return expanded

    def upsert_stale_many(
        self, targets: Sequence[tuple[str, str, str]], *, reset_retry: bool = False,
    ) -> int:
        """Durably seed several ``stale`` rows in ONE transaction (all-or-nothing).

        ``/lcm rollups rebuild`` queues every requested target before applying
        the per-pass build budget. Seeding each target in its own transaction let
        a mid-batch failure leave some targets seeded and others absent (e.g. a
        missing month with no row); seeding them together makes the batch
        atomic — a failure on any target rolls the whole seed back so no target
        is left half-queued (maintainer #391 D2). For each target, a
        currently-``building`` row is left untouched; any other existing row is
        re-staled with ``generation`` advanced, which invalidates any older
        build token for that row. Explicitly requested periods also lose their
        fingerprint so a later maintenance pass rebuilds them with the current
        summarizer. Implicit week and month targets retain their fingerprints.
        """
        rows = self._expand_stale_targets(targets)
        if not rows:
            return 0
        requested = set(targets)
        affected = 0
        with self._zone_checked_write() as matches:
            if not matches:
                return 0
            for period_kind, period_start, scope in rows:
                cur = self._conn.execute(
                    """
                    INSERT INTO lcm_rollups(period_kind, period_start, scope, status)
                    VALUES(?, ?, ?, 'stale')
                    ON CONFLICT(period_kind, period_start, scope) DO UPDATE SET
                        status = 'stale',
                        generation = lcm_rollups.generation + 1,
                        source_fingerprint = CASE WHEN ? THEN NULL
                            ELSE lcm_rollups.source_fingerprint END,
                        error = CASE WHEN ? THEN NULL ELSE lcm_rollups.error END,
                        lease_expires_at = NULL,
                        lease_nonce = ''
                    WHERE lcm_rollups.status != 'building'
                    """,
                    (period_kind, period_start, scope, (period_kind, period_start, scope) in requested,
                     reset_retry and (period_kind, period_start, scope) in requested),
                )
                affected += int(cur.rowcount or 0)
                if reset_retry and cur.rowcount and period_kind == "week":
                    self._conn.execute(
                        """UPDATE lcm_rollups SET status='stale', generation=generation + 1,
                               lease_expires_at=NULL, lease_nonce=''
                           WHERE period_kind='month' AND period_start=date(?, 'start of month') AND scope=?
                             AND period_start=date(?, '+6 days', 'start of month')
                             AND (source_fingerprint GLOB 'first:*' OR source_fingerprint GLOB 'catchup:first:*')""",
                        (period_start, scope, period_start),
                    )
        return affected

    def seed_missing(self, targets: Sequence[tuple[str, str, str]]) -> None:
        """Create only absent requested periods, preserving concurrent builds."""
        if targets:
            with self._write_transaction():
                self._conn.executemany(
                    """
                    INSERT INTO lcm_rollups(period_kind, period_start, scope, status)
                    VALUES(?, ?, ?, 'stale')
                    ON CONFLICT(period_kind, period_start, scope) DO NOTHING
                    """,
                    targets,
                )

    def defer_incomplete(self, token: RollupBuildToken, reason: str, *, wait_for_change: bool = True) -> bool:
        """Release a claimed aggregate build back to ``stale`` with a reason.

        Called when a claimed aggregate cannot be published because a constituent
        daily is missing/stale/building. Guarded by the build token
        (compare-and-set on ``generation`` for a row this builder still owns), so
        a superseded builder's deferral cannot erase a newer ready aggregate that
        another builder published in the meantime. ``generation`` is left
        unchanged (a deferral is not an input change). Returns ``True`` when the
        owned ``building`` row was released, ``False`` when superseded.
        """
        if token.retry and wait_for_change:
            reason = token.retry.encode(reason, token.generation)
        with self._write_transaction():
            cur = self._conn.execute(
                """
                UPDATE lcm_rollups
                SET status = 'stale', error = ?, lease_expires_at = NULL,
                    lease_nonce = ''
                WHERE rollup_id = ? AND generation = ? AND lease_nonce = ?
                  AND status = 'building'
                """,
                (
                    canonical_text(reason), int(token.rollup_id), int(token.generation),
                    str(token.nonce),
                ),
            )
        return int(cur.rowcount or 0) > 0

    def park_refused(self, token: RollupBuildToken, reason: str, park_key: str) -> bool:
        """Release an owned build and remember the input its model chain refused."""
        if token.retry:
            token.retry.fingerprint = ""
            reason = token.retry.encode(reason, token.generation)
        with self._write_transaction():
            cur = self._conn.execute(
                """
                UPDATE lcm_rollups
                SET status = 'stale', error = ?, lease_expires_at = NULL, lease_nonce = '',
                    source_fingerprint = CASE WHEN source_fingerprint GLOB ? THEN ? ELSE ? END
                WHERE rollup_id = ? AND generation = ? AND lease_nonce = ?
                  AND status = 'building'
                """,
                (
                    canonical_text(reason), CATCHUP_FINGERPRINT_GLOB,
                    CATCHUP_FINGERPRINT_PREFIX + park_key, park_key,
                    int(token.rollup_id), int(token.generation), str(token.nonce),
                ),
            )
        return int(cur.rowcount or 0) > 0

    def resolve_no_source(self, token: RollupBuildToken) -> bool:
        """Clear a claimed period that turned out to have no source content.

        A period can go ``stale`` yet have no summary node to build from (all its
        sources were deleted, or a rebuild request seeded a contentless target).
        Such a period must not linger ``stale`` forever consuming a per-pass build
        slot: this deletes the claimed row (and its sources) iff this builder
        still owns it (compare-and-set on ``generation`` AND ``status =
        'building'``, so a row that already left ``building`` at the same
        generation cannot be deleted out from under a newer state — same
        terminal-transition invariant as :meth:`mark_ready`, maintainer #387 A1).
        A later covering publication re-seeds a fresh ``stale`` row. Returns
        ``True`` when cleared, ``False`` when superseded (a newer invalidation is
        left to rebuild).
        """
        with self._write_transaction():
            cur = self._conn.execute(
                "DELETE FROM lcm_rollups WHERE rollup_id = ? AND generation = ? "
                "AND lease_nonce = ? AND status = 'building'",
                (int(token.rollup_id), int(token.generation), str(token.nonce)),
            )
            if int(cur.rowcount or 0) > 0:
                self._conn.execute(
                    "DELETE FROM lcm_rollup_sources WHERE rollup_id = ?",
                    (int(token.rollup_id),),
                )
        return int(cur.rowcount or 0) > 0

    def reclaim_stale_building(self, now: str | None = None, *, limit: int = 256) -> int:
        """Flip expired ``building`` rows back to ``stale`` so a crashed build is
        retried. Advances ``generation`` so the crashed builder, if it ever
        returns, cannot publish over the reclaimed (and possibly re-superseded)
        row.
        """
        cutoff = now or self._now()
        with self._write_transaction():
            cur = self._conn.execute(
                """
                UPDATE lcm_rollups
                SET status = 'stale',
                    generation = generation + 1,
                    lease_expires_at = NULL,
                    lease_nonce = ''
                WHERE rollup_id IN (
                    SELECT rollup_id FROM lcm_rollups
                    WHERE status = 'building'
                      AND lease_expires_at IS NOT NULL
                      AND lease_expires_at < ?
                    ORDER BY lease_expires_at, rollup_id
                    LIMIT ?
                )
                """,
                (cutoff, max(0, int(limit))),
            )
        return int(cur.rowcount or 0)

    def has_pending_invalidations(self, scope: str | None = None) -> bool:
        """Check for durable mutation debt using the pending-event index."""
        if scope is None:
            row = self._conn.execute(
                "SELECT 1 FROM lcm_rollup_invalidations ORDER BY event_id LIMIT 1"
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT 1 FROM lcm_rollup_invalidations WHERE scope=? "
                "ORDER BY event_id LIMIT 1",
                (scope,),
            ).fetchone()
        return row is not None

    def drain_invalidations(
        self, *, event_limit: int = 256, day_budget: int = 256
    ) -> int:
        """Apply a bounded number of invalidated calendar days, resuming durably.

        ``event_limit`` caps event-row enumeration while ``day_budget`` caps the
        total calendar expansion across those events. A long-span event stores
        its next unprocessed day and remains pending until a later pass.
        """
        bounded_events = max(0, int(event_limit))
        remaining_days = max(0, int(day_budget))
        if bounded_events == 0 or remaining_days == 0:
            return 0
        # Every drain, from any caller, first moves the store to this calendar.
        # An empty outbox then still takes no writer lock.
        noted = self.reconcile_calendar()
        if not self.has_pending_invalidations():
            return 0
        with self._zone_checked_write() as matches:
            if not matches:
                return 0
            rows = self._conn.execute(
                """
                SELECT event_id, node_id, scope, covered_start, covered_end, next_day
                FROM lcm_rollup_invalidations
                ORDER BY event_id
                LIMIT ?
                """,
                (bounded_events,),
            ).fetchall()
            if not rows:
                return 0
            pending = self._conn.execute(
                "SELECT value FROM metadata WHERE key=?", (_DAY_MOVE_OUTBOX_KEY,),
            ).fetchone() if noted else None
            before_move = int(pending[0]) if pending else 0
            processed_days = 0
            for row in rows:
                # Pending history must share the migration's budget. Coverage published
                # after it can create new periods through the normal invalidation path.
                parked = WAITS_FINGERPRINT if row["event_id"] <= before_move else None
                valid_days = []
                for raw in (row["covered_start"], row["covered_end"]):
                    try:
                        valid_days.append(self.calendar.day(float(raw)))
                    except (TypeError, ValueError, OverflowError, OSError):
                        pass
                if len(valid_days) < 2:
                    logger.warning(
                        "Setting aside rollup invalidation event_id=%s outside the supported date range "
                        "(scope=%s node_id=%s covered_start=%r covered_end=%r)",
                        row["event_id"], row["scope"], row["node_id"], row["covered_start"], row["covered_end"],
                    )
                    if not valid_days:
                        self._conn.execute(
                            "DELETE FROM lcm_rollup_invalidations WHERE event_id=?",
                            (int(row["event_id"]),),
                        )
                        continue
                    # Preserve the valid endpoint so a mixed-unit row still invalidates its real day.
                    start = end = valid_days[0]
                else:
                    start, end = valid_days
                if end < start:
                    start, end = end, start
                current = (
                    date.fromisoformat(str(row["next_day"]))
                    if row["next_day"]
                    else start
                )
                while current <= end and remaining_days > 0:
                    day_start, week_start, month_start = self._period_starts_for_day(
                        current
                    )
                    self._conn.execute(
                        """
                        INSERT INTO lcm_rollups(
                            period_kind, period_start, scope, status, source_fingerprint
                        ) VALUES
                            ('day', ?, ?, 'stale', ?),
                            ('week', ?, ?, 'stale', ?),
                            ('month', ?, ?, 'stale', ?)
                        ON CONFLICT(period_kind, period_start, scope) DO UPDATE SET
                            status='stale', generation=lcm_rollups.generation + 1,
                            lease_expires_at=NULL, lease_nonce='',
                            source_fingerprint=CASE WHEN excluded.source_fingerprint IS NULL
                                AND lcm_rollups.source_fingerprint='waits:'
                                THEN NULL ELSE lcm_rollups.source_fingerprint END
                        """,
                        (
                            day_start, str(row["scope"]), parked,
                            week_start, str(row["scope"]), parked,
                            month_start, str(row["scope"]), parked,
                        ),
                    )
                    current_done = current == end or current == date.max
                    if not current_done:
                        current += timedelta(days=1)
                    processed_days += 1
                    remaining_days -= 1
                    if current_done:
                        current = None
                        break
                if current is None or current > end:
                    self._conn.execute(
                        "DELETE FROM lcm_rollup_invalidations WHERE event_id=?",
                        (int(row["event_id"]),),
                    )
                else:
                    self._conn.execute(
                        "UPDATE lcm_rollup_invalidations SET next_day=? WHERE event_id=?",
                        (current.isoformat(), int(row["event_id"])),
                    )
                    break
                if remaining_days == 0:
                    break
        return processed_days

    def ready_rollups_for_window(
        self,
        period_kind: str,
        start: str,
        end: str,
        scope: str,
    ) -> list[dict[str, object]]:
        rows = self._conn.execute(
            """
            SELECT *
            FROM lcm_rollups
            WHERE period_kind = ?
              AND period_start >= ?
              AND period_start <= ?
              AND scope = ?
              AND status = 'ready'
            ORDER BY period_start
            """,
            (period_kind, start, end, scope),
        ).fetchall()
        return [self._row_to_rollup(row) for row in rows]

    def close(self) -> None:
        conn = getattr(self, "_conn", None)
        if conn is not None:
            try:
                held_checkpoint(conn)
            except sqlite3.Error:
                pass
            conn.close()
            self._conn = None

    def __del__(self) -> None:  # pragma: no cover - defensive resource cleanup
        try:
            self.close()
        except Exception:
            pass


def _purge_owner_notes(conn, sessions_sql, args):
    """A removed session takes the owner notes of a time zone change with it."""
    if stored_rollup_zone(conn) is not None:  # Owner notes come only with a change of zone.
        conn.execute(
            f"DELETE FROM lcm_rollup_state WHERE period_kind GLOB 'owner:*' AND scope IN ({sessions_sql})", args,
        )


register_session_purge("rollup_owner_notes", _purge_owner_notes)
