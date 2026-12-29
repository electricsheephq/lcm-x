"""Flag-gated temporal rollup construction and engine wiring helpers."""

from __future__ import annotations

import hashlib
import json
import logging
from calendar import monthrange
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Callable, Sequence

from . import escalation
from .config import LCMConfig, hermes_auxiliary_compression_max_concurrency
from .dag import SummaryDAG
from .day_sources import day_coverage, day_sources, first_level_day_sources, scope_own_times
from .escalation import (
    SummarySpendGuard, _deterministic_truncate, summarize_with_escalation, summary_route_available,
)
from .rollup_periods import UTC_CALENDAR, RollupCalendar, CoverageNode, canonical_frontier, load_source_lineage, store_calendar
from .rollup_store import (
    CATCHUP_FINGERPRINT_GLOB, CATCHUP_FINGERPRINT_PREFIX, RollupBuildToken, RollupStore, read_rollup_retry,
)
from .sqlite_util import _sqlite_savepoint
from .summary_prefix import is_cover_note, load_legacy_coverage_line, verify_summary_prefix
from .summary_stamps import strip_leading_coverage_lines
from .tokens import count_tokens

logger = logging.getLogger(__name__)

Summarizer = Callable[..., tuple[str, int]]
_FAILED_ROLLUP_BACKOFF = timedelta(seconds=30)
_DAY_COVERAGE_GRACE = timedelta(hours=24)
_ATTEMPT_COOLDOWN = timedelta(hours=1)
# One summary call of a week or month; two of them fit into a build's claim.
_AGGREGATE_CALL_SECONDS = 600.0
# One of a day; three of them fit, and a first-level day can make three.
_DAY_CALL_SECONDS = 300.0
# The outcomes of a request that no model answered.
_NO_ANSWER = {escalation.SummaryOutcomeKind.FAILURE.name, escalation.SummaryOutcomeKind.CONFIG_ERROR.name}
# The second, shorter form of such a week or month asks for at most this many tokens and reserves twice as many.
_AGGREGATE_SECOND_FORM_TOKENS = 4_000
# A period's own text up to this size is stored without a call, as a small first-level source is (#605).
_OWN_TEXT_MAX_TOKENS = 512
# The second request of a day that has nothing but messages from shared summaries gives them cut to this size.
_CUT_DAY_TOKENS = 4_000
# What a tool returned is shortened to this, if a day's own messages don't fit otherwise.
_TOOL_CHARACTERS = 200
# A model with a small window gets the messages of at most so many summaries one by one: each costs a request.
_MOST_APART = 6
# A complete answer up to this size is stored even if it is not shorter than what the model was given.
_ACCEPTED_ANSWER_TOKENS = 5_000
_FRONTIER_WORK_LIMIT = 4_096
_FRONTIER_TOTAL_LIMIT = 65_536
_MAINTENANCE_CANDIDATE_WINDOW = 64
# #669: rollups record circuit results under their own keys, never the live route's.
_ROLLUP_ROUTE_KEY_PREFIX = "<rollup>:"
_PARK_REASON = (
    "incomplete: input does not fit the summary model's context window; parked until its sources change"
)
_FIRST_DATE_POLICY = (
    "Write events in the past with their dates. Interpret 'today', 'now', and 'current' using each source's dates. "
    "For a source spanning multiple days, omit a claim unless dated evidence places it on the target day. "
    "Preserve dates already stated in the source exactly as stated. "
    "Write the date (YYYY-MM-DD) instead of 'today', 'now', or 'currently'."
)

_PENDING_ROLLUPS_SQL = """
    SELECT period_kind, period_start
    FROM lcm_rollups
    WHERE scope = ?
      AND status = 'stale'
      AND period_kind = 'day'
      AND period_start < ?
      AND (built_at IS NULL OR built_at <= ?)
    ORDER BY period_start DESC
    LIMIT ?
"""

_CATCHUP_ROLLUPS_SQL = """
    SELECT period_kind, period_start
    FROM lcm_rollups
    WHERE scope = ?
      AND status = 'stale'
      AND {period_filter}
      AND period_start < ?
      AND built_at > ?
      AND failed_at IS NULL
      AND source_fingerprint GLOB ?
    ORDER BY period_start DESC
    LIMIT ?
"""

_CATCHUP_DAYS_SQL = _CATCHUP_ROLLUPS_SQL.format(period_filter="period_kind = 'day'")
_CATCHUP_AGGREGATES_SQL = _CATCHUP_ROLLUPS_SQL.format(period_filter="period_kind IN ('week', 'month')")

_PENDING_AGGREGATES_SQL = """
    SELECT period_kind, period_start
    FROM lcm_rollups
    WHERE scope = ?
      AND status = 'stale'
      AND period_kind IN ('week', 'month')
      AND period_start < ?
      AND (built_at IS NULL OR built_at <= ?)
    ORDER BY period_start DESC
    LIMIT ?
"""

_FAILED_ROLLUPS_SQL = """
    SELECT period_kind, period_start
    FROM lcm_rollups
    WHERE scope = ?
      AND status = 'failed'
      AND period_kind = 'day'
      AND (failed_at IS NULL OR failed_at <= ?)
      AND period_start < ?
      AND (built_at IS NULL OR built_at <= ?)
    ORDER BY period_start DESC
    LIMIT ?
"""

_FAILED_AGGREGATES_SQL = """
    SELECT period_kind, period_start
    FROM lcm_rollups
    WHERE scope = ?
      AND status = 'failed'
      AND period_kind IN ('week', 'month')
      AND (failed_at IS NULL OR failed_at <= ?)
      AND period_start < ?
      AND (built_at IS NULL OR built_at <= ?)
    ORDER BY period_start DESC
    LIMIT ?
"""


class RollupWorkLimitExceeded(RuntimeError):
    """Raised when a canonical rollup read would exceed its work budget."""


class _ContinuationSpendGuard:
    """A per-build view that leaves calls for the next compaction."""

    def __init__(self, guard: SummarySpendGuard, reserve: int):
        self._guard = guard
        self._reserve = reserve
        self.refused = False

    def remaining(self, *, now: float | None = None) -> float:
        remaining = self._guard.remaining(now=now)
        return remaining if remaining > self._reserve else 0

    def allows(self, *, now: float | None = None) -> bool:
        return self.remaining(now=now) > 0 and self._guard.allows(now=now)

    def try_record_call(self, *, now: float | None = None) -> bool:
        guard = self._guard
        if guard.max_calls <= 0:
            return True
        current_time = escalation.time.monotonic() if now is None else now
        # The operator rebuild also spends on this guard. Check the reserve
        # under the same lock as the charge so another caller cannot race it.
        with guard._lock:
            if current_time < guard._backoff_until:
                return False
            guard._prune(current_time)
            remaining = guard.max_calls - len(guard._calls)
            if remaining <= 0:
                return False
            if remaining <= self._reserve:
                self.refused = True
                return False
            guard._record_call_locked(current_time)
            return True


class _OneSlotSpendGuard:
    """The build's guard, which also refuses a call once Hermes allows one compression call at a time."""

    def __init__(self, guard: SummarySpendGuard | _ContinuationSpendGuard | None, one_slot: Callable[[], bool]):
        self._guard = guard
        self._one_slot = one_slot
        self.refused = False

    def try_record_call(self, *, now: float | None = None) -> bool:
        if self._one_slot():
            self.refused = True
            return False
        return self._guard is None or self._guard.try_record_call(now=now)


class _OneSlot(Exception):
    """Hermes now allows one compression call at a time: the build gives its claim back."""


class RollupLevel3NotStored(RuntimeError):
    """#669: the summary came back as a level 3 cut; the rollup stays pending,
    as it does when the continuation spend reserve refuses a call.
    """

    def __init__(self, source_tokens: int, *, reason: str = "summary at level 3"):
        super().__init__(reason)
        self.source_tokens = source_tokens


class RollupContextLengthRefused(RollupLevel3NotStored):
    """Every route refused the period's full input for size."""


def _rollup_park_key(
    fingerprint: str, config: LCMConfig, *, target_tokens: int, max_tokens: int,
) -> str:
    return "parked:" + _stable_hash([fingerprint, _summary_controls(config), target_tokens, max_tokens])


def _park_context_length_refusal(
    store: RollupStore, token: RollupBuildToken, kind: str, period: date, park_key: str,
) -> None:
    store.park_refused(token, _PARK_REASON, park_key)
    logger.warning("LCM rollup %s %s: %s", kind, period, _PARK_REASON)


def _defer_level3(store: RollupStore, token: RollupBuildToken, kind: str, exc: RollupLevel3NotStored) -> None:
    store.defer_incomplete(token, f"incomplete: {exc}; not stored")
    logger.warning("LCM rollup not stored: %s (rollup %d %s, source_tokens=%d)",
                   exc, token.rollup_id, kind, exc.source_tokens)


def initialize_rollup_invalidation_outbox(dag: SummaryDAG, config: LCMConfig | None = None) -> None:
    """Enable mutation triggers before the feature can publish summary nodes; note a new store's own time zone."""
    store = RollupStore(dag.db_path, opening_config=config)
    store.close()


def _as_date(value: date | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def _stable_hash(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_node_pages(
    connection, sql, params, *, page_size: int, total_limit: int | None = None, label: str = "",
):
    """Read ascending node IDs from a caller-owned snapshot."""
    rows = []
    after = float("-inf")
    fetch_limit = page_size if total_limit is None else page_size + 1
    while True:
        page = connection.execute(sql, (*params, after, fetch_limit)).fetchall()
        if total_limit is not None and len(rows) + len(page) > total_limit:
            raise RollupWorkLimitExceeded(f"{label} exceeds bounded work limit ({total_limit})")
        rows.extend(page[:page_size])
        if len(page) < fetch_limit:
            return rows
        after = page[page_size - 1][0]


def _scope_frontier(
    dag: SummaryDAG, scope: str, *, page_size: int | None = None, total_limit: int | None = None,
) -> list[dict[str, object]]:
    """Load a scope frontier without retaining its TEMP-staging snapshot."""
    with dag._db_lock:
        connection = dag.connection
        if connection is None:
            return []
        with _sqlite_savepoint(connection):
            return _scope_frontier_staged(dag, scope, page_size=page_size, total_limit=total_limit)


def _scope_frontier_staged(
    dag: SummaryDAG, scope: str, *, page_size: int | None = None, total_limit: int | None = None,
) -> list[dict[str, object]]:
    """The scope's canonical frontier nodes with normalized interval bounds.

    Loads every summary node for ``scope`` and applies the shared interval-aware
    :func:`canonical_frontier`: a node condensed by a higher-depth parent anywhere
    in the scope is suppressed, so a parent that spans several days stands in for
    the children it covers even when those children land on adjacent days. Each
    SQL enumeration is capped; exceeding the cap fails closed instead of silently
    returning a non-canonical prefix.
    """
    # All temp tables below belong to this SQLite connection, not to a thread.
    # Keep the probe, staging table, ordered read, and transitive-lineage temp
    # walk under one DAG lock so concurrent scopes cannot clear or replace one
    # another's staged IDs.
    with dag._db_lock:
        connection = dag.connection
        if connection is None:
            return []
        limit = _FRONTIER_WORK_LIMIT if total_limit is None else total_limit
        if page_size is None:
            # The session index can stop at the sentinel without sorting.
            id_rows = connection.execute(
                "SELECT node_id FROM summary_nodes WHERE session_id = ? LIMIT ?",
                (scope, limit + 1),
            ).fetchall()
            if len(id_rows) > limit:
                raise RollupWorkLimitExceeded(f"scope frontier exceeds bounded work limit ({limit})")
        else:
            id_rows = _read_node_pages(
                connection,
                "SELECT node_id FROM summary_nodes WHERE session_id = ? AND node_id > ? "
                "ORDER BY node_id LIMIT ?",
                (scope,), page_size=page_size, total_limit=limit, label="scope frontier",
            )
        if not id_rows:
            return []

        connection.execute(
            "CREATE TEMP TABLE IF NOT EXISTS lcm_scope_frontier_ids "
            "(node_id INTEGER PRIMARY KEY) WITHOUT ROWID"
        )
        connection.execute("DELETE FROM temp.lcm_scope_frontier_ids")
        try:
            connection.executemany(
                "INSERT INTO temp.lcm_scope_frontier_ids(node_id) VALUES(?)",
                ((int(row[0]),) for row in id_rows),
            )
            sql = """
                SELECT node.node_id, node.depth, node.summary, node.source_ids,
                       node.source_type,
                       COALESCE(node.earliest_at, node.created_at) AS earliest_at,
                       COALESCE(node.latest_at, node.created_at) AS latest_at
                FROM temp.lcm_scope_frontier_ids wanted
                JOIN summary_nodes node ON node.node_id = wanted.node_id
            """
            if page_size is None:
                rows = connection.execute(
                    sql + "ORDER BY COALESCE(node.latest_at, node.created_at), node.node_id"
                ).fetchall()
            else:
                rows = _read_node_pages(
                    connection, sql + "WHERE wanted.node_id > ? ORDER BY node.node_id LIMIT ?",
                    (), page_size=page_size,
                )
                rows.sort(key=lambda row: (row[6] is not None, row[6], row[0]))
        finally:
            connection.execute("DELETE FROM temp.lcm_scope_frontier_ids")

        candidates: list[CoverageNode] = []
        meta: dict[int, dict[str, object]] = {}
        for row in rows:
            if is_cover_note(row[2]):
                continue
            node_id = int(row[0])
            source_type = str(row[4] or "")
            source_node_ids: tuple[int, ...] = ()
            if source_type == "nodes" and row[3]:
                try:
                    source_node_ids = tuple(
                        int(value) for value in json.loads(row[3])
                    )
                except (TypeError, ValueError):
                    source_node_ids = ()
            latest_at = row[6]
            candidates.append(
                CoverageNode(
                    node_id=node_id,
                    depth=int(row[1] or 0),
                    source_node_ids=source_node_ids,
                    earliest_at=row[5],
                    latest_at=latest_at,
                )
            )
            earliest_at = row[5]
            covered_start = float(earliest_at) if earliest_at is not None else None
            covered_end = float(latest_at) if latest_at is not None else None
            if (
                covered_start is not None
                and covered_end is not None
                and covered_end < covered_start
            ):
                covered_start, covered_end = covered_end, covered_start
            meta[node_id] = {
                "summary": str(row[2] or ""),
                "covered_start": covered_start,
                "covered_end": covered_end,
            }
        try:
            source_lineage = load_source_lineage(
                connection,
                [candidate.node_id for candidate in candidates],
                limit=limit,
                **({"page_size": page_size} if page_size is not None else {}),
            )
        except RuntimeError as exc:
            raise RollupWorkLimitExceeded(str(exc)) from exc

        frontier: list[dict[str, object]] = []
        for node in canonical_frontier(candidates, source_lineage=source_lineage):
            info = meta[node.node_id]
            frontier.append(
                {
                    "node_id": node.node_id,
                    "summary": info["summary"],
                    "covered_start": info["covered_start"],
                    "covered_end": info["covered_end"],
                }
            )
        return frontier


def _daily_sources(
    dag: SummaryDAG, scope: str, day: date, *,
    page_size: int | None = None, total_limit: int | None = None, calendar=UTC_CALENDAR,
) -> list[dict[str, object]]:
    """Return canonical frontier nodes whose full interval intersects ``day``.

    A condensed child and its condensing parent must not both feed rollups: the
    parent already covers the child's lineage. Crucially the parent may land on a
    DIFFERENT day than the child (its span crosses midnight), so the suppression
    is computed over the whole scope's frontier, not just this day's rows — a
    child on Jul15 covered by a parent whose representative day is Jul16 is
    suppressed from Jul15, and the parent feeds every UTC day its full interval
    intersects, so adjacent dailies use one canonical lineage (maintainer #388
    B1 / #389 source-dedup).
    """
    day_start, day_end = _day_window(calendar, day)
    if day_start == day_end:
        return []
    return [
        {"node_id": node["node_id"], "summary": node["summary"]}
        for node in _scope_frontier(dag, scope, page_size=page_size, total_limit=total_limit)
        if node["covered_start"] is not None
        and node["covered_end"] is not None
        and float(node["covered_start"]) < day_end
        and float(node["covered_end"]) >= day_start
    ]


def _summary_controls(config: LCMConfig) -> dict[str, object]:
    version = getattr(config, "summary_prompt_version", 1)
    return {
        "model": config.summary_model,
        "reasoning_effort": config.summary_reasoning_effort,
        "timeout": config.summary_timeout_ms / 1000.0,
        "l2_budget_ratio": config.l2_budget_ratio,
        "custom_instructions": config.custom_instructions,
        "fallback_models": config.summary_fallback_models,
        "prompt_version": version,
        **({"prompt_scope": "rollup"} if version in (4, 5) else {}),
    }


def _call_seconds(kind: str, config: LCMConfig) -> float:
    """The limit of one summary call: more than a compaction's 120 s, because no reply waits for it, unless one was set.

    A slow model can't finish a busy day or a week in 120 s, and every failure pauses it for the other texts as well.
    Exactly 120 s in the profile is not a choice: older Hermes versions saved that default into it. The limit stays out
    of ``_summary_controls``, whose values decide whether a parked or waiting row is tried again.
    """
    default = (config.summary_timeout_ms == LCMConfig.summary_timeout_ms and config.config_sources.get(
        "summary_timeout_ms", "default") in ("default", "config_yaml:auxiliary.compression.timeout"))
    if not default:
        return config.summary_timeout_ms / 1000.0
    return _DAY_CALL_SECONDS if kind == "day" else _AGGREGATE_CALL_SECONDS


def longest_build_seconds(kind: str, config: LCMConfig) -> float:
    """About the time of a build whose calls (level 1, then level 2) all run into their limit, on every route.

    A first-level day can make one more call first, with its own messages.
    Not a ceiling: Hermes' own fallback, a streamed answer or an answer over the cap makes a build longer.
    """
    routes = len(escalation._summary_model_chain(config.summary_model, config.summary_fallback_models))
    return (2 * routes + (kind == "day" and config.rollup_from_first_level)) * _call_seconds(kind, config)


class _BuildRoutes:
    """The circuit breaker while a build asks for one text: a model that was let in gets both of the text's requests.

    The second asks for a shorter text if the first fails. The breaker's count of failures outlives its pause, so
    after two failed requests every later build got one request only, and a slow model that needs the shorter form
    wrote nothing more.
    """

    def __init__(self, breaker):
        self._breaker, self._let_in = breaker, set()

    def __getattr__(self, name):
        return getattr(self._breaker, name)

    def allows(self, key, **options) -> bool:
        if key not in self._let_in and self._breaker.allows(key, **options):
            self._let_in.add(key)
        return key in self._let_in

    def record_config_error(self, key, **details):
        self._let_in.discard(key)  # The provider can't serve this model: no second request.
        return self._breaker.record_config_error(key, **details)


def _summarize_capped(
    text: str,
    *,
    kind: str = "day",
    target_tokens: int,
    max_tokens: int,
    config: LCMConfig,
    summarizer: Summarizer,
    circuit_breaker: object | None,
    spend_guard: object | None,
    local_days: bool = False,
    own_text: str | None = None,
    one_try: bool = False,
) -> tuple[str, int]:
    """Use escalation until the result is within the configured hard cap.

    ``own_text`` is what the period consists of; a very short one is returned without a request.
    ``one_try`` makes one request only and raises if it brings no text within the cap.
    """
    target = max(1, min(int(target_tokens), int(max_tokens)))
    hard_max = max(1, int(max_tokens))
    candidate = text
    previous_tokens = count_tokens(candidate)
    attempt_outcomes: list | None = []
    dated = config.rollup_from_first_level or local_days
    own_max = min(_OWN_TEXT_MAX_TOKENS, config.l3_truncate_tokens, hard_max)
    if own_text is not None and count_tokens(own_text) <= own_max:
        return own_text, count_tokens(own_text)
    options = {"one_try": True} if one_try else {}
    if config.rollup_from_first_level:
        options["accept_tokens"] = min(_ACCEPTED_ANSWER_TOKENS, hard_max)

    while True:
        summary, level = summarizer(
            candidate,
            source_tokens=max(1, previous_tokens),
            token_budget=target,
            l3_truncate_tokens=hard_max,
            # New for each round: a text over the cap is shortened without a model that was paused meanwhile.
            circuit_breaker=None if circuit_breaker is None else _BuildRoutes(circuit_breaker),
            spend_guard=spend_guard,
            route_key_prefix=_ROLLUP_ROUTE_KEY_PREFIX,
            context_length_rescue=attempt_outcomes is not None,
            attempt_outcomes=attempt_outcomes,
            **({"policy_context": _FIRST_DATE_POLICY} if dated else {}),
            **{**_summary_controls(config), "timeout": _call_seconds(kind, config)},
            **options,
        )
        if isinstance(spend_guard, _ContinuationSpendGuard) and spend_guard.refused:
            raise RollupLevel3NotStored(max(1, previous_tokens), reason="continuation spend reserve reached")
        summary = str(summary)
        if level == 3 and (summary != text or dated):
            if attempt_outcomes and all(
                kind == escalation.SummaryOutcomeKind.CONTEXT_LENGTH.name for _, _, kind in attempt_outcomes
            ):
                chain_keys = {
                    _ROLLUP_ROUTE_KEY_PREFIX + model
                    for model in escalation._summary_model_chain(config.summary_model, config.summary_fallback_models)
                }
                if chain_keys == {key for level, key, _ in attempt_outcomes if level == 1} == {key for level, key, _ in attempt_outcomes if level == 2}:
                    raise RollupContextLengthRefused(max(1, previous_tokens))
            reason = "copied rollup input" if summary == text else "summary at level 3"
            raise RollupLevel3NotStored(max(1, previous_tokens), reason=reason)
        if getattr(config, "summary_coverage_line", False):
            summary = strip_leading_coverage_lines(summary)
            if not summary.strip():
                raise (escalation.LargeSummaryInputRejected if one_try else ValueError)("empty rollup summary")
        summary_tokens = count_tokens(summary)
        if summary_tokens <= hard_max:
            break
        if one_try:
            raise escalation.LargeSummaryInputRejected("summary over the cap")
        if summary_tokens >= previous_tokens:
            summary = _deterministic_truncate(summary, hard_max)
            summary_tokens = count_tokens(summary)
            break
        candidate = summary
        previous_tokens = summary_tokens
        attempt_outcomes = None
    if dated and summary == text:
        if one_try:
            raise escalation.LargeSummaryInputRejected("copied rollup input")
        raise RollupLevel3NotStored(previous_tokens, reason="copied rollup input")
    return summary, summary_tokens


def _mark_failed(
    store: RollupStore,
    token: RollupBuildToken | None,
    exc: Exception,
    *,
    kind: str,
    period: date | None,
) -> None:
    recorded = None
    if token is not None:
        try:
            # Generation-guarded: a superseded builder's late exception must not
            # flip a newer ready/stale row to failed (maintainer #387 blocker 2).
            recorded = store.mark_failed(token, f"{type(exc).__name__}: {exc}")
        except Exception:
            logger.debug("LCM temporal rollup failure state could not be persisted", exc_info=True)
    rollup = f", rollup {token.rollup_id}" if token is not None else ""
    details = (kind, period if period is not None else "unknown", type(exc).__name__, rollup)
    if recorded is False:
        logger.debug(
            "LCM temporal rollup build failure was not recorded for %s %s (%s%s)",
            *details, exc_info=True,
        )
        return
    logger.warning("LCM temporal rollup build failed for %s %s (%s%s)", *details)
    logger.debug("LCM temporal rollup build failed", exc_info=True)


def _restore_unchanged_rollup(
    store: RollupStore,
    token: RollupBuildToken,
    source_ids: Sequence[int],
    fingerprint: str,
    *,
    max_tokens: int,
    **publication,
) -> bool | None:
    if (
        token.summary is None
        or token.source_fingerprint != fingerprint
        or token.token_count is None
        or token.token_count > max(1, int(max_tokens))
    ):
        return False
    # A rejected publication on a superseded lease needs no provider call.
    if token.retry:
        token.retry.fingerprint = fingerprint
    published = store.mark_ready(token, token.summary, token.token_count, source_ids, fingerprint, **publication)
    return True if published or not publication else None


class _ClaimLost(Exception):
    pass


def _while_claimed(store, token, summarizer):
    """Ask the model only while the claim is this build's own; a change of zone revokes every claim."""
    if not (store.calendar.enabled or store.noted):
        return summarizer

    def summarize(*args, **kwargs):
        if store.connection.execute(
            "SELECT 1 FROM lcm_rollups WHERE rollup_id=? AND status='building' AND generation=? AND lease_nonce=?",
            (token.rollup_id, token.generation, token.nonce),
        ).fetchone() is None:
            raise _ClaimLost
        return summarizer(*args, **kwargs)
    return summarize


def _read_first(dag, read):
    with dag._db_lock, _sqlite_savepoint(dag.connection):
        return read(dag.connection)


def _own_times(connection, config, scope, calendar):
    return scope_own_times(connection, scope, calendar) if config.event_time_dates else None


def _first_day_sources(connection, config, scope, day, cap, *, calendar, work=None):
    start, end = _day_window(calendar, _as_date(day))
    if start == end:
        return []  # A date the zone skipped has no sources.
    return first_level_day_sources(connection, scope, start, end, cap=cap, work=work, calendar=calendar,
                                   own=_own_times(connection, config, scope, calendar))


def _first_day_input(connection, config, scope, day, cap, calendar):
    sources = _first_day_sources(connection, config, scope, day, cap, calendar=calendar)
    if sources is None:
        return None
    if not sources:
        return [], "", "", []
    text = "\n\n".join(f"[Summary node {node}]\n{header}\n{body}" for node, header, body, _ in sources)
    # The key of a summary that crosses midnight holds the size of the day's own messages: reading and
    # preparing their text is left to the build.
    fingerprint = "first:" + _stable_hash([
        [node, header, hashlib.sha256(body.encode("utf-8")).hexdigest(), *([[list(row) for row in connection.execute(
            "SELECT store_id, length(content), length(tool_calls) FROM messages "
            "WHERE store_id IN (SELECT value FROM json_each(?)) ORDER BY store_id", (json.dumps(own),),
        )]] if own else [])]
        for node, header, body, own in sources
    ])
    return sorted(source[0] for source in sources), fingerprint, text, sources


def _mark(fingerprint, sources, late=False):
    """The fingerprint of a day's text; it also names the day's messages in summaries that hold other days' as well.

    ``late``: a summary with nothing but other days' messages was stored on the day, too, which a text made with
    ``event_time_dates`` off would hold.
    """
    shared = sorted([node, list(own)] for node, *_, own in sources if own)
    return f"{fingerprint}:{_stable_hash(shared)[:16]}" if shared or late else fingerprint


def day_text_messages(connection, config, scope, day, rollup_id, mark, calendar, leaves=()):
    """The day's messages that its stored text took from summaries with other days; None if it holds another day's words.

    Older versions put such summaries in whole or left no mark, and a time of sending can be filled in later. ``leaves``
    are the reader's (``DaySources``). Only if the text doesn't fit them, it is read as a build would read it.
    With ``event_time_dates`` off, a text made with it on counts as wrong: nobody would name what it lacks.
    """
    nodes = {node for node, in connection.execute(
        "SELECT node_id FROM lcm_rollup_sources WHERE rollup_id = ?", (rollup_id,))}
    mark = (mark or "").removeprefix(CATCHUP_FINGERPRINT_PREFIX)
    plain = ":".join(mark.split(":")[:2])
    if not config.event_time_dates:
        return frozenset() if mark == plain else None

    def held(sources):
        messages = frozenset(message for node, *_, own in sources if node in nodes for message in own)
        if nodes <= {source[0] for source in sources} and (
                mark in (_mark(plain, sources), _mark(plain, sources, True))
                or mark == plain and nodes and not messages):
            return messages

    if leaves and (messages := held(leaves)) is not None:
        return messages
    try:
        sources = _first_day_sources(connection, config, scope, day, _FRONTIER_TOTAL_LIMIT, calendar=calendar)
    except OverflowError:
        sources = None
    if sources is None:
        return frozenset()  # Nothing can be proved, and no build would bring another text.
    return held(sources)


def _own_day_text(dag, config, scope, sources, hermes_home, limit, short=False):
    """The day's input with its own messages in place of each summary that also holds others.

    They read as in the input of a first-level summary. A tool call whose result came on another day is kept.
    Such a summary is left out if its messages can't be read or don't fit beside the rest into ``limit`` tokens. If the
    day has nothing else, they are cut to it. ``short`` gives only the beginning of what tools returned. Also returns the
    summaries that stand in the input uncut (``lcm_recent`` names the messages of the others), and the day's own text,
    oldest first: None if it isn't complete.

    With ``event_time_dates`` off nothing would name them. Then there is no input if anything doesn't fit, and the
    messages behind the whole summaries count, too.
    """
    from .engine import LeafPrepUnavailable, _serialize_leaf_input, restore_saved_media
    from .leaf_prep import _ROW_COLUMNS, _decode_row, _summary_input
    from .message_analysis import _tool_call_id

    chosen = "FROM messages WHERE store_id IN (SELECT value FROM json_each({})) "

    def read(connection, node, own):
        rows = connection.execute(
            f"SELECT {_ROW_COLUMNS} {chosen.format('?')}ORDER BY store_id", (json.dumps(own),)).fetchall()
        whole = chosen.format("(SELECT source_ids FROM summary_nodes WHERE node_id = ?)")
        answered = {str(row[0]).strip() for row in connection.execute(
            f"SELECT tool_call_id {whole}AND role = 'tool' AND tool_call_id IS NOT NULL", (node,))}
        rows = [row for row in map(_decode_row, rows) if has_own_words(row)]
        # Hermes can join a user message it kept to the next one; the joined row then holds both.
        twice = [one["role"] == after["role"] == "user" and str(after["content"]).startswith(
            f"{str(one['content']).rstrip()}\n\n") for one, after in zip(rows, rows[1:])]
        return [row for row, again in zip(rows, [*twice, False]) if not again], answered

    def has_own_words(row):
        """Cut an LCM summary that the host merged in front of a user message, as compaction does."""
        if row["role"] != "user" or not isinstance(content := row["content"], str):
            return True
        end, _ = verify_summary_prefix(content, lambda node: load_legacy_coverage_line(
            dag.connection, dag.get_node(node)), lambda session: session in (scope, row["session_id"]))
        for separator in ("\n\n---\n\n", "\n\n"):
            if end and content.startswith(separator, end):
                row["content"] = content[end + len(separator):]
                break
        return not end or bool(content[end:].strip())

    parts = {node: f"[Summary node {node}]\n{header}\n{body}" for node, header, body, own in sources if not own}
    held, whole, room = set(parts), not short, limit - count_tokens("\n\n".join(parts.values()))
    if not config.event_time_dates:
        sizes = [size for size, in _read_first(dag, lambda connection: connection.execute(
            "SELECT source_token_count FROM summary_nodes WHERE node_id IN (SELECT value FROM json_each(?))",
            (json.dumps(list(parts)),)).fetchall())]
        room = limit - sum(sizes) if all(sizes) else -1  # An unknown size counts as too long.
    for node, header, body, own in sources:
        if own:
            rows, answered = _read_first(dag, lambda connection: read(connection, node, own))
            owner = rows[0]["session_id"] if rows else scope  # After a rotation the messages stay with the old session.
            messages = _summary_input(rows, config, hermes_home, owner)
            answered -= {str(message.get("tool_call_id") or "").strip() for message in messages}
            saved = {}
            for index, message in enumerate(messages):
                if isinstance(message.get("tool_calls"), list):
                    # The serializer drops a call without a result here, unless the call has no id.
                    message["tool_calls"] = [
                        {**call, "id": "", "tool_call_id": ""} if _tool_call_id(call) in answered else call
                        for call in message["tool_calls"]
                    ]
                try:
                    messages[index] = restore_saved_media(
                        message, config=config, hermes_home=hermes_home, session_id=owner, saved_tool_payloads=saved)
                except LeafPrepUnavailable:
                    saved[id(message)] = None  # The saved file is gone: its placeholder stays.
            whole = whole and None not in saved.values() and not any(
                str(message.get("content")).startswith("[Externalized payload: kind=") for message in messages)
            if short:
                messages = [{**message, "content": f"{text[:_TOOL_CHARACTERS]} ...[truncated]"} if message.get("role") == "tool"
                            and isinstance(text := message.get("content"), str) and len(text) > _TOOL_CHARACTERS
                            and not text.lstrip().startswith("[Externalized") else message for message in messages]
            serialize = partial(_serialize_leaf_input, config=config, hermes_home=hermes_home, session_id=owner,
                                externalize_write=False, saved_tool_payloads=saved, budget_tokens=limit)
            try:
                body, clipped = serialize(messages)
            except LeafPrepUnavailable:  # A long tool result without its saved file.
                whole = False
                if not config.event_time_dates:
                    parts[node] = f"[Summary node {node}]\n{header}\n{body}"
                continue
            top = f"[Summary node {node}]\n{header.partition('; whole ')[0]}\n"
            heading = count_tokens(top + "\n\n") if limit < config.leaf_chunk_tokens else 0  # Counts in the smallest request.
            size = count_tokens(body) + heading
            if not config.event_time_dates and (clipped or size > room):
                return "", set(), None
            budget = limit
            while not parts and size > limit and len(messages) > 1:
                if budget > limit // 2:  # The cut leaves 3,000 characters of each message.
                    budget = budget * 3 // 4
                else:  # Every second pair goes, so that both sides stay.
                    messages = [m for n, m in enumerate(messages) if n % 4 < 2] if len(messages) > 2 else messages[:1]
                clipped = True
                size = count_tokens(body := serialize(messages, budget_tokens=budget)[0]) + heading
            if not parts and size > limit:  # One message is left, and it alone is too long for a very small limit.
                body, clipped = _deterministic_truncate(body, limit - count_tokens(top)), True
                size = count_tokens(top + body)
                if not body or size > limit:
                    whole = False
                    continue
            if parts and (clipped or size > room):
                whole = False
                continue
            room -= size
            whole = whole and not clipped
            held |= set() if clipped else {node}
            parts[node] = top + body
    texts = [parts[node] for node, *_ in sources if node in parts]
    return "\n\n".join(texts), held, "\n\n".join(reversed(texts)) if whole else None


def _rollup_retry_policy(config):
    return _stable_hash([_summary_controls(config), config.rollup_daily_target_tokens,
                         config.rollup_daily_max_tokens, config.rollup_aggregate_max_tokens,
                         config.rollup_paged_read_enabled]) if config.rollup_from_first_level else ""


def build_day(
    store: RollupStore,
    dag: SummaryDAG,
    config: LCMConfig,
    scope: str,
    period_date: date | str,
    *,
    summarizer: Summarizer | None = None,
    circuit_breaker: object | None = None,
    spend_guard: object | None = None,
    attempt_cutoff: str | None = None,
    catchup: bool = False,
    hermes_home: str = "",
) -> dict[str, object] | None:
    """Build one UTC daily rollup without allowing failures into the caller."""
    token: RollupBuildToken | None = None
    day: date | None = None
    try:
        summarizer = summarizer or summarize_with_escalation
        day = _as_date(period_date)
        store.drain_invalidations(event_limit=256, day_budget=256)
        # Capture the build token (advancing the generation) BEFORE reading the
        # source snapshot, so an invalidation that arrives while we build is
        # guaranteed to supersede this token's mark_ready — a snapshot read
        # before the claim could otherwise be published stale (maintainer #388
        # blocker: capture-token-first).
        token = store.upsert_building(
            "day", day.isoformat(), scope, attempt_cutoff=attempt_cutoff, catchup=catchup,
            retry_policy=_rollup_retry_policy(config),
        )
        if token is None:
            return None
        summarizer = _while_claimed(store, token, summarizer)
        page = {"page_size": _FRONTIER_WORK_LIMIT} if config.rollup_paged_read_enabled else {}
        read_options = dict(page, total_limit=_FRONTIER_TOTAL_LIMIT) if page else {}
        publication, first_sources = {}, []
        if config.rollup_from_first_level:
            cap = read_options.get("total_limit", _FRONTIER_WORK_LIMIT)
            def read(connection):
                return _first_day_input(connection, config, scope, day, cap, store.calendar)
            inputs = _read_first(dag, read)
            if inputs is None:
                store.defer_incomplete(token, f"incomplete: unresolved day {day}")
                return None
            source_ids, fingerprint, text, first_sources = inputs
            publication = {"validate": lambda connection: read(connection) == inputs}
            _, week, month = store._period_starts_for_day(day)
            publication["parents"] = [("week", week), ("month", month)]
        else:
            sources = _daily_sources(dag, scope, day, calendar=store.calendar, **read_options)
            source_ids = sorted(int(source["node_id"]) for source in sources)
            fingerprint = _stable_hash(
                [
                    [int(source["node_id"]), hashlib.sha256(str(source["summary"]).encode("utf-8")).hexdigest()]
                    for source in sorted(sources, key=lambda source: int(source["node_id"]))
                ]
            )
            text = "\n\n".join(
                f"[Summary node {source['node_id']}]\n{source['summary']}"
                for source in sources
            )
        if not source_ids:
            # A stale day with no summary node to build from must resolve, not
            # linger stale forever consuming a per-pass build slot (maintainer
            # #388 blocker: no-source jobs).
            store.resolve_no_source(token)
            return None

        # Name the date and zone so a summary over midnight is not written twice.
        heading = f"[Target day {day} ({store.calendar.name})]\n" if store.calendar.enabled else ""
        target_tokens = config.rollup_daily_target_tokens
        max_tokens = config.rollup_daily_max_tokens
        park_key = _rollup_park_key(
            fingerprint, config, target_tokens=target_tokens, max_tokens=max_tokens,
        )
        if attempt_cutoff is not None and token.source_fingerprint == park_key:
            store.park_refused(token, _PARK_REASON, park_key)
            return None
        stored, stored_ids = fingerprint, source_ids
        late = config.event_time_dates and first_sources and len(source_ids) < len(_read_first(dag, lambda connection: (
            _first_day_sources(connection, replace(config, event_time_dates=False), scope, day, cap, calendar=store.calendar))) or ())
        if config.event_time_dates and (late or any(own for *_, own in first_sources)):
            # A text stays with the summaries that it was made of, unless one changed or it holds other messages now.
            stored_ids = [node for node, in store.connection.execute(
                "SELECT node_id FROM lcm_rollup_sources WHERE rollup_id = ?", (token.rollup_id,))]
            stored = _mark(fingerprint, first_sources, late)
        if attempt_cutoff is not None and (restored := _restore_unchanged_rollup(
            store, token, stored_ids, stored, max_tokens=max_tokens, **publication,
        )) is not False:
            return store.get_rollup("day", day.isoformat(), scope, **page) if restored else None
        if token.retry:
            token.retry.fingerprint = fingerprint

        def summarize_day(text, **options):
            return _summarize_capped(
                heading + text,
                kind="day",
                target_tokens=target_tokens,
                max_tokens=max_tokens,
                config=config,
                summarizer=summarizer,
                circuit_breaker=circuit_breaker,
                spend_guard=spend_guard,
                local_days=store.calendar.enabled,
                **options,
            )

        summary = None
        if any(own for *_, own in first_sources):
            def own_input(sources, limit=config.leaf_chunk_tokens, short=False):
                return _own_day_text(dag, config, scope, sources, hermes_home or str(Path(dag.db_path).parent), limit, short)

            whole = [source for source in first_sources if not source[3]]
            alone, held_alone, _ = own_input(whole) if config.event_time_dates else (text, source_ids, None)
            try:
                wide = config.leaf_chunk_tokens * (2 if config.event_time_dates else 1)
                text, held, own_text = own_input(first_sources, wide)
                if config.event_time_dates and len(held) < len(first_sources):
                    text, held, own_text = own_input(first_sources, wide, True)
            except Exception:
                logger.warning("LCM rollup day %s: own messages not readable, using its summaries", day, exc_info=True)
                text, held, own_text = alone, held_alone, None
            if not config.event_time_dates and not 0 < count_tokens(text) <= config.leaf_chunk_tokens:
                text = alone
            if text != alone:
                # A model with a small window refuses a wide request; then each shared summary's messages get a small one first.
                few = sum(bool(own) for *_, own in first_sources) <= _MOST_APART
                for apart in (False, True) if few and count_tokens(text) > config.leaf_chunk_tokens else (False,):
                    try:
                        if apart:
                            told, held = [], set()
                            for node, header, body, own in first_sources:
                                uncut = {node}
                                if own:
                                    body, uncut, _ = own_input([(node, header, body, own)], short=True)
                                    body = body and summarize_day(body, one_try=True)[0]
                                told += [(node, header.partition("; whole ")[0], body, [])] if body else []
                                held |= uncut
                            text, *_ = own_input(told)
                        summary, token_count = summarize_day(text, own_text=own_text, one_try=True)
                        break
                    except escalation.LargeSummaryInputRejected as exc:  # Whatever else is raised ends the build.
                        logger.info("LCM rollup day %s: no text from its own messages (%s), using less of them", day, exc)
                else:
                    text = alone
                    if config.event_time_dates:
                        text, held, _ = own_input(
                            whole or first_sources, min(_CUT_DAY_TOKENS, config.leaf_chunk_tokens) - count_tokens(heading), True)
            if not text:
                store.defer_incomplete(token, f"incomplete: own messages of {day} not readable")
                return None
            if config.event_time_dates:
                source_ids, fingerprint = sorted(held), _mark(fingerprint, first_sources)
        elif late:
            fingerprint = _mark(fingerprint, first_sources, late)
        if summary is None:
            summary, token_count = summarize_day(text)
        published = store.mark_ready(token, summary, token_count, source_ids, fingerprint, **publication)
        if not published and (publication or store.calendar.enabled or store.noted):
            return None
        if published and not publication:
            # A (re)built daily makes any already-published week/month that
            # covered the previous daily outdated: stale them so they rebuild
            # from the new daily (maintainer #388 blocker 5 — aggregate rebuild).
            store.stale_aggregates_for_day(day, scope)
        return store.get_rollup("day", day.isoformat(), scope, **page)
    except RollupContextLengthRefused:
        _park_context_length_refusal(store, token, "day", day, park_key)
        return None
    except _ClaimLost:
        return None
    except _OneSlot:
        store.release_claim(token)
        return None
    except RollupLevel3NotStored as exc:
        _defer_level3(store, token, "day", exc)
        return None
    except Exception as exc:
        _mark_failed(store, token, exc, kind="day", period=day)
        return None


def _period_window(period_kind: str, period_start: date | str) -> tuple[date, date]:
    start = _as_date(period_start)
    if period_kind == "day":
        return start, start
    if period_kind == "week":
        start -= timedelta(days=start.weekday())
        return start, start + timedelta(days=6)
    if period_kind == "month":
        start = start.replace(day=1)
        return start, start.replace(day=monthrange(start.year, start.month)[1])
    raise ValueError(f"unsupported aggregate period: {period_kind}")


def _period_end(period_kind: str, period_start: date | str, calendar=UTC_CALENDAR) -> datetime:
    _, last_day = _period_window(period_kind, period_start)
    return datetime.combine(
        last_day + timedelta(days=1), datetime.min.time(), tzinfo=calendar.zone,
    )


def _day_window(calendar, day: date) -> tuple[float, float]:
    """Epoch bounds of a calendar day. A local day can last 23 or 25 hours, or none."""
    start = datetime.combine(day, datetime.min.time(), tzinfo=calendar.zone)
    return start.timestamp(), _period_end("day", day, calendar).timestamp()


def _daily_statuses(
    store: RollupStore,
    start: date,
    end: date,
    scope: str,
) -> dict[str, dict[str, object]]:
    connection = store.connection
    if connection is None:
        return {}
    rows = connection.execute(
        """
        SELECT period_start, status, source_fingerprint, summary, token_count, rollup_id
        FROM lcm_rollups
        WHERE period_kind = 'day'
          AND period_start >= ?
          AND period_start <= ?
          AND scope = ?
        ORDER BY period_start
        """,
        (start.isoformat(), end.isoformat(), scope),
    ).fetchall()
    return {
        str(row["period_start"]): {
            "status": str(row["status"]),
            "source_fingerprint": (row["source_fingerprint"] or "").removeprefix(CATCHUP_FINGERPRINT_PREFIX) or None,
            "summary": row["summary"],
            "token_count": row["token_count"],
            "rollup_id": int(row["rollup_id"]),
        }
        for row in rows
    }


def _days_with_content(
    dag: SummaryDAG,
    scope: str,
    start: date,
    end: date,
    *,
    page_size: int | None = None,
    total_limit: int | None = None, calendar=UTC_CALENDAR,
) -> set[str]:
    """Calendar days in ``[start, end]`` that have canonical-frontier content for ``scope``.

    A rollup consumes the scope's canonical frontier; a day counts as having
    content when a frontier node's full interval intersects it. This MUST use
    the same frontier as :func:`_daily_sources`. A parent that spans an idle
    day counts as content for that day, even without a leaf there. A day with
    no frontier content legitimately has no daily rollup.
    """
    frontier = _scope_frontier(dag, scope, page_size=page_size, total_limit=total_limit)
    result: set[str] = set()
    current = start
    while current <= end:
        day_start, day_end = _day_window(calendar, current)
        if day_start < day_end and any(
            node["covered_start"] is not None
            and node["covered_end"] is not None
            and float(node["covered_start"]) < day_end
            and float(node["covered_end"]) >= day_start
            for node in frontier
        ):
            result.add(current.isoformat())
        current += timedelta(days=1)
    return result


def _rollup_source_ids(
    store: RollupStore, rollup_ids: Sequence[int], *,
    page_size: int | None = None, total_limit: int | None = None,
) -> list[int]:
    if not rollup_ids or store.connection is None:
        return []
    placeholders = ",".join("?" for _ in rollup_ids)
    params = [int(rollup_id) for rollup_id in rollup_ids]
    sql = f"""
        SELECT DISTINCT node_id
        FROM lcm_rollup_sources
        WHERE rollup_id IN ({placeholders})
    """
    if page_size is None:
        rows = store.connection.execute(sql + "ORDER BY node_id", params).fetchall()
    else:
        with store._write_lock, _sqlite_savepoint(store.connection):
            rows = _read_node_pages(
                store.connection, sql + "AND node_id > ? ORDER BY node_id LIMIT ?", params,
                page_size=page_size, total_limit=total_limit, label="aggregate source union",
            )
    return [int(row[0]) for row in rows]


def _canonical_aggregate_sources(
    dag: SummaryDAG, source_ids: Sequence[int], *,
    page_size: int | None = None, total_limit: int | None = None,
) -> list[dict[str, object]]:
    """Resolve aggregate sources without retaining a TEMP-staging snapshot."""
    with dag._db_lock:
        connection = dag.connection
        if connection is None:
            return []
        with _sqlite_savepoint(connection):
            return _canonical_aggregate_sources_staged(
                dag, source_ids, page_size=page_size, total_limit=total_limit,
            )


def _canonical_aggregate_sources_staged(
    dag: SummaryDAG, source_ids: Sequence[int], *,
    page_size: int | None = None, total_limit: int | None = None,
) -> list[dict[str, object]]:
    """Resolve one bounded canonical node frontier for aggregate publication."""
    unique_ids = list(dict.fromkeys(int(node_id) for node_id in source_ids))
    limit = _FRONTIER_WORK_LIMIT if total_limit is None else total_limit
    if len(unique_ids) > limit:
        raise RollupWorkLimitExceeded(
            f"aggregate frontier exceeds bounded work limit ({limit})"
        )
    if not unique_ids:
        return []
    # Aggregate staging and the shared lineage temp walk use the same connection
    # and therefore participate in the same serialization contract as scopes.
    with dag._db_lock:
        connection = dag.connection
        if connection is None:
            return []
        connection.execute(
            "CREATE TEMP TABLE IF NOT EXISTS lcm_aggregate_source_ids "
            "(node_id INTEGER PRIMARY KEY) WITHOUT ROWID"
        )
        connection.execute("DELETE FROM temp.lcm_aggregate_source_ids")
        try:
            connection.executemany(
                "INSERT INTO temp.lcm_aggregate_source_ids(node_id) VALUES(?)",
                ((node_id,) for node_id in unique_ids),
            )
            sql = """
                SELECT node.node_id, node.depth, node.summary, node.source_ids,
                       node.source_type,
                       COALESCE(node.earliest_at, node.created_at),
                       COALESCE(node.latest_at, node.created_at)
                FROM temp.lcm_aggregate_source_ids wanted
                JOIN summary_nodes node ON node.node_id = wanted.node_id
            """
            if page_size is None:
                rows = connection.execute(sql + "ORDER BY node.node_id").fetchall()
            else:
                rows = _read_node_pages(
                    connection, sql + "WHERE wanted.node_id > ? ORDER BY node.node_id LIMIT ?",
                    (), page_size=page_size,
                )
            source_lineage = load_source_lineage(
                connection, unique_ids, limit=limit,
                **({"page_size": page_size} if page_size is not None else {}),
            )
        except RuntimeError as exc:
            raise RollupWorkLimitExceeded(str(exc)) from exc
        finally:
            connection.execute("DELETE FROM temp.lcm_aggregate_source_ids")
    candidates: list[CoverageNode] = []
    summaries: dict[int, str] = {}
    for row in rows:
        parent_sources: tuple[int, ...] = ()
        if str(row[4] or "") == "nodes" and row[3]:
            try:
                parent_sources = tuple(int(value) for value in json.loads(row[3]))
            except (TypeError, ValueError):
                parent_sources = ()
        node_id = int(row[0])
        candidates.append(
            CoverageNode(
                node_id=node_id,
                depth=int(row[1] or 0),
                source_node_ids=parent_sources,
                earliest_at=row[5],
                latest_at=row[6],
            )
        )
        summaries[node_id] = str(row[2] or "")
    return [
        {"node_id": node.node_id, "summary": summaries[node.node_id]}
        for node in canonical_frontier(candidates, source_lineage=source_lineage)
    ]


def _defer_for_pending_days(
    store: RollupStore,
    token: RollupBuildToken,
    scope: str,
    content_days: set[str],
    statuses: dict[str, dict[str, object]],
) -> bool:
    pending_days = sorted(
        day_key for day_key in content_days if statuses.get(day_key, {}).get("status") != "ready"
    )
    if not pending_days:
        return False
    now = datetime.now(timezone.utc)
    store.seed_missing([
        ("day", day_key, scope)
        for day_key in pending_days
        if day_key not in statuses and _period_end("day", day_key, store.calendar) <= now
    ])
    preview = ", ".join(pending_days[:5])
    store.defer_incomplete(token, f"incomplete: {len(pending_days)} daily rollup(s) not ready ({preview})")
    return True


def _first_aggregate_input(connection, config, kind, start, end, scope, cap, calendar):
    rows = {
        (row[0], row[1]): row[2:] for row in connection.execute(
            "SELECT period_kind, period_start, status, source_fingerprint, summary, rollup_id "
            "FROM lcm_rollups WHERE scope = ? AND period_kind IN ('day', 'week') "
            "AND period_start BETWEEN ? AND ?",
            (scope, start.isoformat(), end.isoformat()),
        )
    }
    required, blocked, missing, work = set(), [], [], {}
    building = False

    def ready(child):
        nonlocal building
        row = rows.get(child)
        building |= row is not None and row[0] == "building"
        label = " ".join(child)
        if row and row[0] == "ready":
            if (row[1] or "").removeprefix(CATCHUP_FINGERPRINT_PREFIX).startswith("first:"):
                return
            label = f"old-form {label}, rebuild it"
        blocked.append(label)
        if row is None:
            missing.append((*child, scope))

    for offset in range((end - start).days + 1):
        day = start + timedelta(days=offset)
        selected = _first_day_sources(connection, config, scope, day, cap, work=work, calendar=calendar)
        if selected is None:
            blocked.append(f"unresolved day {day}")
        if selected == []:
            continue
        daily = ("day", day.isoformat())
        if selected is not None:
            ready(daily)
        monday, sunday = _period_window("week", day)
        whole_week = kind == "month" and start <= monday and sunday <= end
        required.add(("week", monday.isoformat()) if whole_week else daily)
    for child in sorted(required):
        if child[0] == "week":
            ready(child)
    if blocked or not required:
        return ([], "", ""), blocked, missing, building

    children = [(kind, key, rows[kind, key][2]) for kind, key in sorted(required, key=lambda child: child[1])]
    ids = [rows[child][3] for child in required]
    source_ids = [row[0] for row in connection.execute(
        "SELECT DISTINCT node_id FROM lcm_rollup_sources WHERE rollup_id IN "
        "(SELECT value FROM json_each(?)) ORDER BY node_id LIMIT ?", (json.dumps(ids), cap + 1),
    )]
    if len(source_ids) > cap:
        raise RollupWorkLimitExceeded(f"aggregate source union exceeds bounded work limit ({cap})")
    text = "\n\n".join(f"[{kind.title()} {key} ({calendar.name})]\n{body}" for kind, key, body in children)
    return (source_ids, "first:" + _stable_hash(children), text), blocked, missing, building


def _build_first_aggregate(store, dag, config, token, kind, start, end, scope,
                           summarizer, circuit_breaker, spend_guard, attempt_cutoff, page, cap):
    def read(connection):
        return _first_aggregate_input(connection, config, kind, start, end, scope, cap, store.calendar)

    snapshot = _read_first(dag, read)
    (source_ids, fingerprint, text), blocked, missing, building = snapshot
    if blocked:
        now = datetime.now(timezone.utc)
        store.seed_missing([target for target in missing if _period_end(*target[:2], store.calendar) <= now])
        store.defer_incomplete(token, "incomplete: " + ", ".join(blocked), wait_for_change=not building)
        return None
    if not text:
        store.resolve_no_source(token)
        return None
    max_tokens = config.rollup_aggregate_max_tokens
    # Days that tell their own day in full are longer together. The second form leaves them more of a small window.
    second_form = _AGGREGATE_SECOND_FORM_TOKENS / max(1, max_tokens)
    config = replace(config, l2_budget_ratio=min(config.l2_budget_ratio, second_form))
    park_key = _rollup_park_key(fingerprint, config, target_tokens=max_tokens, max_tokens=max_tokens)
    if attempt_cutoff is not None and token.source_fingerprint == park_key:
        store.park_refused(token, _PARK_REASON, park_key)
        return None
    def validate(connection):
        return read(connection) == snapshot
    parents = [("month", start.replace(day=1).isoformat())] if kind == "week" and start.month == end.month else []
    if not (attempt_cutoff is not None and (restored := _restore_unchanged_rollup(
        store, token, source_ids, fingerprint, max_tokens=max_tokens, validate=validate, parents=parents,
    )) is not False):
        try:
            token.retry.fingerprint = fingerprint
            summary, count = _summarize_capped(
                text, kind=kind, target_tokens=max_tokens, max_tokens=max_tokens, config=config,
                summarizer=summarizer, circuit_breaker=circuit_breaker, spend_guard=spend_guard, own_text=text,
            )
        except RollupContextLengthRefused:
            _park_context_length_refusal(store, token, kind, start, park_key)
            return None
        restored = store.mark_ready(token, summary, count, source_ids, fingerprint, validate=validate, parents=parents)
    return store.get_rollup(kind, start.isoformat(), scope, **page) if restored else None


def _build_aggregate(
    period_kind: str,
    store: RollupStore,
    dag: SummaryDAG,
    config: LCMConfig,
    scope: str,
    period_start: date | str,
    *,
    summarizer: Summarizer | None,
    circuit_breaker: object | None,
    spend_guard: object | None,
    attempt_cutoff: str | None,
    catchup: bool,
) -> dict[str, object] | None:
    token: RollupBuildToken | None = None
    start: date | None = None
    try:
        summarizer = summarizer or summarize_with_escalation
        start, end = _period_window(period_kind, period_start)
        store.drain_invalidations(event_limit=256, day_budget=256)
        # Capture the build token (advancing the generation) BEFORE reading the
        # daily-status snapshot, so a daily (re)build that stales this aggregate
        # while we build supersedes this token's mark_ready — reading dailies
        # before the claim could otherwise publish an aggregate that omits a
        # just-rebuilt daily (maintainer #388 blocker: capture-token-first).
        token = store.upsert_building(
            period_kind, start.isoformat(), scope, attempt_cutoff=attempt_cutoff, catchup=catchup,
            retry_policy=_rollup_retry_policy(config),
        )
        if token is None:
            return None
        summarizer = _while_claimed(store, token, summarizer)
        if config.rollup_from_first_level:
            page = {"page_size": _FRONTIER_WORK_LIMIT} if config.rollup_paged_read_enabled else {}
            cap = _FRONTIER_TOTAL_LIMIT if page else _FRONTIER_WORK_LIMIT
            return _build_first_aggregate(
                store, dag, config, token, period_kind, start, end, scope,
                summarizer, circuit_breaker, spend_guard, attempt_cutoff, page, cap,
            )
        statuses = _daily_statuses(store, start, end, scope)

        # Completeness gate (maintainer #388 blocker 5): only publish a ready
        # aggregate when every day that HAS content in the window has a ready
        # daily rollup. A content day that is missing/stale/building blocks the
        # aggregate, which is released back to stale (token-guarded) with a
        # recorded reason so it rebuilds once the daily catches up. Days with no
        # content do not block.
        page = {"page_size": _FRONTIER_WORK_LIMIT} if config.rollup_paged_read_enabled else {}
        read_options = dict(page, total_limit=_FRONTIER_TOTAL_LIMIT) if page else {}
        content_days = _days_with_content(dag, scope, start, end, calendar=store.calendar, **read_options)
        if _defer_for_pending_days(store, token, scope, content_days, statuses):
            return None

        days: list[dict[str, object]] = []
        ready: list[tuple[str, dict[str, object]]] = []
        current = start
        while current <= end:
            day_key = current.isoformat()
            row = statuses.get(day_key)
            status = str(row["status"]) if row else "missing"
            fingerprint_value: object = status
            if row and status == "ready":
                fingerprint_value = row.get("source_fingerprint") or _stable_hash(row.get("summary") or "")
                ready.append((day_key, row))
            days.append({"day": day_key, "status": status, "fingerprint": fingerprint_value})
            current += timedelta(days=1)

        if not ready:
            # No ready constituent daily to aggregate: clear the claimed row so
            # it does not linger stale consuming a build slot (a later daily
            # (re)build re-stales the aggregate via stale_aggregates_for_day).
            store.resolve_no_source(token)
            return None

        fingerprint = _stable_hash(days)
        max_tokens = config.rollup_aggregate_max_tokens
        park_key = _rollup_park_key(fingerprint, config, target_tokens=max_tokens, max_tokens=max_tokens)
        if attempt_cutoff is not None and token.source_fingerprint == park_key:
            store.park_refused(token, _PARK_REASON, park_key)
            return None
        constituent_source_ids = _rollup_source_ids(
            store,
            [int(row["rollup_id"]) for _day_key, row in ready],
            **read_options,
        )
        frontier_sources = _canonical_aggregate_sources(dag, constituent_source_ids, **read_options)
        if not frontier_sources:
            store.defer_incomplete(token, "incomplete: no canonical aggregate sources")
            return None
        source_ids = [int(source["node_id"]) for source in frontier_sources]
        if attempt_cutoff is not None and _restore_unchanged_rollup(
            store, token, source_ids, fingerprint, max_tokens=max_tokens,
        ):
            return store.get_rollup(period_kind, start.isoformat(), scope, **page)
        text = "\n\n".join(
            f"[Summary node {source['node_id']}]\n{source['summary']}"
            for source in frontier_sources
        )
        if store.calendar.enabled:
            text = f"[Target {period_kind} {start} ({store.calendar.name})]\n{text}"
        summary, token_count = _summarize_capped(
            text,
            kind=period_kind,
            target_tokens=max_tokens,
            max_tokens=max_tokens,
            config=config,
            summarizer=summarizer,
            circuit_breaker=circuit_breaker,
            spend_guard=spend_guard,
            local_days=store.calendar.enabled,
        )
        # A merge during summarization can span an idle day without a leaf
        # invalidation. Recheck completeness before publishing the aggregate.
        content_days = _days_with_content(dag, scope, start, end, calendar=store.calendar, **read_options)
        if _defer_for_pending_days(store, token, scope, content_days, _daily_statuses(store, start, end, scope)):
            return None
        if not store.mark_ready(token, summary, token_count, source_ids, fingerprint) and (store.calendar.enabled or store.noted):
            return None
        return store.get_rollup(period_kind, start.isoformat(), scope, **page)
    except RollupContextLengthRefused:
        _park_context_length_refusal(store, token, period_kind, start, park_key)
        return None
    except _ClaimLost:
        return None
    except _OneSlot:
        store.release_claim(token)
        return None
    except RollupLevel3NotStored as exc:
        _defer_level3(store, token, period_kind, exc)
        return None
    except Exception as exc:
        _mark_failed(store, token, exc, kind=period_kind, period=start)
        return None


def build_week(
    store: RollupStore,
    dag: SummaryDAG,
    config: LCMConfig,
    scope: str,
    period_start: date | str,
    *,
    summarizer: Summarizer | None = None,
    circuit_breaker: object | None = None,
    spend_guard: object | None = None,
    attempt_cutoff: str | None = None,
    catchup: bool = False,
) -> dict[str, object] | None:
    return _build_aggregate(
        "week", store, dag, config, scope, period_start,
        summarizer=summarizer,
        circuit_breaker=circuit_breaker,
        spend_guard=spend_guard,
        attempt_cutoff=attempt_cutoff,
        catchup=catchup,
    )


def build_month(
    store: RollupStore,
    dag: SummaryDAG,
    config: LCMConfig,
    scope: str,
    period_start: date | str,
    *,
    summarizer: Summarizer | None = None,
    circuit_breaker: object | None = None,
    spend_guard: object | None = None,
    attempt_cutoff: str | None = None,
    catchup: bool = False,
) -> dict[str, object] | None:
    return _build_aggregate(
        "month", store, dag, config, scope, period_start,
        summarizer=summarizer,
        circuit_breaker=circuit_breaker,
        spend_guard=spend_guard,
        attempt_cutoff=attempt_cutoff,
        catchup=catchup,
    )


# NOTE: there is deliberately no ``mark_stale_after_ingest`` raw-ingest hook.
# Staleness is driven SOLELY by summary-node publication
# (:func:`mark_stale_for_published_summary`, wired at every ``_dag.add_node``
# site). A raw-ingest bind-time mark would stale a period before its covering
# summary exists, letting a rebuild publish ``ready`` from the OLD sources and
# omit the not-yet-published leaf (maintainer #388 P1). Rollups consume
# published summary nodes, so publication is the only correct trigger.


def mark_stale_for_published_summary(
    dag: SummaryDAG,
    scope: str,
    latest_at: float | None,
    created_at: float | None = None,
    *,
    earliest_at: float | None = None,
    calendar: RollupCalendar = UTC_CALENDAR,
) -> int:
    """Invalidate the rollups for EVERY calendar day a published summary node covers.

    Rollups consume PUBLISHED summary nodes, not raw messages, so publication is
    the load-bearing staleness signal (maintainer #388 blocker 1): when a summary
    covering days D..D' is published, each of those days and their containing
    week/month must go stale so a later summary cannot leave an older rollup
    ``ready`` and apparently current. A summary whose coverage spans past midnight
    covers more than one day; keying only on ``latest_at`` left the earlier day(s)
    ``ready`` (maintainer #388 B2). The covered span is
    ``[earliest_at, latest_at]`` (each falling back to ``created_at``); the shared
    durable outbox drains the interval in bounded calendar-day chunks. The
    drain first moves the store to ``calendar``, so the caller must pass its own.
    """
    store: RollupStore | None = None
    try:
        if not scope:
            return 0
        store = RollupStore(dag.db_path, calendar)
        return store.drain_invalidations(event_limit=256, day_budget=256) * 3
    except Exception:
        logger.debug("LCM temporal rollup publication staleness update failed", exc_info=True)
        return 0
    finally:
        if store is not None:
            store.close()


def _rollup_route_available(config: LCMConfig, circuit_breaker: object | None) -> bool:
    """#669: the #628 route stop for rollups: the live route, then the rollup's own keys."""
    return all(
        summary_route_available(config.summary_model, config.summary_fallback_models, circuit_breaker,
                                route_key_prefix=prefix)
        for prefix in ("", _ROLLUP_ROUTE_KEY_PREFIX)
    )


def _seed_closed_periods(connection, store, scope, seed, now, within_budget, *, day_candidate=None, wrong=None) -> None:
    targets = []
    for kind, period_start in sorted(seed, key=lambda period: period[1], reverse=True):
        if not within_budget():
            break
        try:
            start, last = _period_window(kind, period_start)
            end = _period_end(kind, start, store.calendar)
        except (ValueError, OverflowError):
            continue
        start_key = start.isoformat()
        if end > now:
            continue
        if (row := store.get_rollup(kind, start_key, scope)) is not None:
            if wrong is not None and kind == "day" and row["status"] == "ready" and wrong(row):
                store.mark_stale_for_day(start, scope)
            continue
        start_ts = datetime.combine(start, datetime.min.time(), tzinfo=store.calendar.zone).timestamp()
        if day_candidate is not None:
            has_content = any(day_candidate(start + timedelta(days=n)) for n in range((last - start).days + 1))
        else:
            has_content = day_sources(connection, (scope,), start_ts, end.timestamp(), cap=_FRONTIER_WORK_LIMIT).nodes
        if has_content:
            targets.append((kind, start_key, scope))
    store.seed_missing(targets)


def _day_due(connection, config, scope, day, end, now, calendar) -> bool:
    if now - end >= _DAY_COVERAGE_GRACE:
        return True
    lo, hi = _day_window(calendar, _as_date(day))
    own = _own_times(connection, config, scope, calendar)
    sources = day_sources(connection, (scope,), lo, hi, cap=_FRONTIER_WORK_LIMIT, own=own)
    coverage = day_coverage(connection, (scope,), lo, hi, sources, sample=_FRONTIER_WORK_LIMIT, own=own)
    return coverage.proof == "exact" and not coverage.uncovered


def _first_candidates(dag, config, scope, now, cap, window, per_turn, coverage, within_budget, build_count,
                      calendar):
    policy = _rollup_retry_policy(config)
    cutoff = (now - _ATTEMPT_COOLDOWN).isoformat()
    for retry in (False, True):
        fresh_builds = build_count()
        for kind in ("day", "week", "month"):
            lower, upper = ("", calendar.day(now).isoformat())
            if per_turn and kind != "day":
                if coverage is None:
                    continue
                lower, upper = coverage
            while within_budget():
                rows = dag.connection.execute(
                    """SELECT period_start, error, COALESCE(built_at, '') FROM lcm_rollups
                       WHERE scope=? AND period_kind=? AND period_start>=? AND period_start<?
                         AND status IN ('stale', 'failed')
                         AND (COALESCE(error, '') NOT LIKE 'rollup-wait ' || generation || ' %'
                              OR (COALESCE(built_at, '') <= ? AND COALESCE(error, '') NOT LIKE
                                  'rollup-wait ' || generation || ' ' || ? || char(10) || '%'))
                         AND (COALESCE(error, '') GLOB 'rollup-retry *') = ?
                       ORDER BY period_start DESC LIMIT ?""",
                    (scope, kind, lower, upper, cutoff, policy, retry, window),
                ).fetchall()
                if not rows:
                    break
                for start, error, built_at in rows:
                    if not within_budget():
                        return
                    if retry and (built_at > cutoff or error.partition("\n")[0].endswith(f"|{policy}")) and _first_retry_waits(
                        dag, config, kind, start, scope, cap, error, now, calendar,
                    ):
                        continue
                    yield kind, start, False, built_at
                    # In a mixed pass, limit retries that actually used a model slot.
                    if retry and fresh_builds and build_count() > fresh_builds:
                        return
                upper = rows[-1][0]


def _first_retry_waits(dag, config, kind, start, scope, cap, error, now, calendar):
    _, due, fingerprint = read_rollup_retry(error)
    if now.isoformat() >= due:
        return False
    try:
        with dag._db_lock, _sqlite_savepoint(dag.connection):
            if kind == "day":
                inputs = _first_day_input(dag.connection, config, scope, start, cap, calendar)
            else:
                day, end = _period_window(kind, start)
                inputs, *_ = _first_aggregate_input(dag.connection, config, kind, day, end, scope, cap, calendar)
    except Exception:
        return True
    return (inputs[1] if inputs else "") == fingerprint.partition("|")[0]


ROLLUP_ERROR_HEADER_MAX_CHARS = 192


def rollup_error_detail(error: str) -> str:
    header, separator, detail = error.partition("\n")
    return detail if separator and header.startswith(("rollup-retry ", "rollup-wait ")) else error


def run_rollup_maintenance(
    dag: SummaryDAG,
    config: LCMConfig,
    scope: str,
    *,
    seed: Sequence[tuple[str, str]] = (),
    after_compaction: bool = False,
    continuation: bool = False,
    circuit_breaker: object | None = None,
    spend_guard: SummarySpendGuard | None = None,
    on_catchup_remaining: Callable[[], None] | None = None,
    usage: list | None = None,
    hermes_home: str = "",
) -> int:
    """Run one bounded pass and return the number of builds that began summarizing.

    If supplied, usage receives the same fields as the per-build INFO records.
    While the profile at ``hermes_home`` allows one compression call at a time, a
    pass only keeps the rows up to date: a build would make a compaction wait.
    """
    store: RollupStore | None = None
    started_at = monotonic()
    try:
        limit = max(0, int(config.rollup_builds_per_pass))
        budget_ms = max(0, int(config.rollup_maintenance_budget_ms))
        connection = dag.connection
        if limit <= 0 or budget_ms <= 0 or connection is None:
            return 0
        turn_key = None
        count = getattr(config, "rollup_builds_per_turn", 0)
        if type(count) is int and count > 0:
            turn_key = (str(Path(dag.db_path).resolve()), str(scope))
        remaining_at_start = spend_guard.remaining() if spend_guard is not None else float("inf")
        made_progress = noted = rebuilding = unanswered = False

        def within_budget() -> bool:
            return (monotonic() - started_at) * 1000 < budget_ms

        def one_slot() -> bool:
            return hermes_auxiliary_compression_max_concurrency(hermes_home) == 1

        def log_one_slot() -> None:
            logger.info(
                "LCM rollup maintenance builds nothing: auxiliary.compression.max_concurrency is 1, "
                "and a build would make a compaction wait"
            )

        def rebuild_left() -> bool:
            # In a store with a zone note, closed rows never built (since a change of zone) ask
            # for follow-up passes, also outside compaction. Per-turn passes wait for turns.
            return noted and connection.execute(
                "SELECT 1 FROM lcm_rollups WHERE scope = ? AND status = 'stale' AND built_at IS NULL AND CASE "
                "period_kind WHEN 'day' THEN period_start WHEN 'week' THEN date(period_start, '+6 days') "
                "ELSE date(period_start, '+1 month', '-1 day') END < ? LIMIT 1", (scope, today),
            ).fetchone() is not None

        def request_follow_up() -> None:
            if turn_key is not None or not (after_compaction or rebuilding) or on_catchup_remaining is None or store.zone_lost:
                return
            # No model answered the newest build, so the next compaction asks again. The pause of a route does not
            # end these passes: with several models one pause is over before the last model gives up.
            if unanswered:
                return
            if spend_guard is not None and remaining_at_start != float("inf"):
                remaining = spend_guard.remaining()
                if remaining != float("inf"):
                    spent = max(0, remaining_at_start - remaining)
                    # Allow for two passes at this call cost (at least one call
                    # per build) and leave the final call that trips the guard.
                    if remaining <= 2 * max(spent, limit):
                        return
            if not one_slot():
                on_catchup_remaining()

        def time_budget_reached() -> bool:
            if within_budget():
                return False
            if made_progress or not continuation:
                request_follow_up()
            return True

        store = RollupStore(dag.db_path, moves_zone=not continuation or bool(seed))
        # The one place a pass turns the configuration into its calendar.
        calendar = store.calendar = store_calendar(store.connection, config)
        config = store.resolve_first_level(config)
        noted = store.reconcile_calendar()
        if store.zone_lost:
            return 0
        # A change of zone that used up the budget leaves a follow-up to build.
        rebuilding = store.zone_moved
        if time_budget_reached():
            return 0
        store.drain_invalidations(event_limit=256, day_budget=256)
        if time_budget_reached():
            return 0
        # Reclaim rows whose build lease expired (a crashed builder left them
        # 'building' forever) back to 'stale' so this pass can retry them
        # (maintainer #388 blocker 2).
        store.reclaim_stale_building(limit=256)
        if time_budget_reached():
            return 0
        now = datetime.now(timezone.utc)
        first = config.rollup_from_first_level
        options = {}
        if first:
            cap = _FRONTIER_TOTAL_LIMIT if config.rollup_paged_read_enabled else _FRONTIER_WORK_LIMIT
            def day_candidate(day):
                try:
                    return _read_first(dag, lambda conn: _first_day_sources(conn, config, scope, day, cap, calendar=calendar)) != []
                except (OverflowError, ValueError):  # Give the bounded builder a row to record the failure.
                    return True
            options["day_candidate"] = day_candidate
        # A day that ``lcm_recent`` was asked for is written anew if its text holds another day's words.
        _seed_closed_periods(connection, store, scope, seed, now, within_budget, **options, wrong=(
            lambda row: day_text_messages(connection, config, scope, row["period_start"], row["rollup_id"],
                                          row["source_fingerprint"], calendar) is None) if first else None)
        coverage = None
        if turn_key is not None and within_budget():
            lookback = getattr(config, "rollup_lookback_days", 90)
            if type(lookback) is not int:
                lookback = 90
            try:
                coverage = _discover_closed_periods(
                    connection, store, turn_key, calendar.day(now), lookback, within_budget, **options,
                )
            except Exception:
                logger.debug("LCM rollup discovery failed", exc_info=True)
        if one_slot():
            log_one_slot()
            return 0
        today = calendar.day(now).isoformat()
        rebuilding = rebuild_left()
        retry_before = (now - _FAILED_ROLLUP_BACKOFF).isoformat()
        attempt_cutoff = (now - _ATTEMPT_COOLDOWN).isoformat()
        # Leave room to look past restores and periods that cannot build yet.
        # Keep a bounded snapshot so claims never run with a read cursor open.
        candidates_per_query = max(_MAINTENANCE_CANDIDATE_WINDOW, limit + 2)
        bounds = (today, attempt_cutoff, candidates_per_query)
        rows = []
        for query, params in () if first else (
            (_PENDING_ROLLUPS_SQL, (scope, *bounds)),
            (_PENDING_AGGREGATES_SQL, (scope, *bounds)),
            (_FAILED_ROLLUPS_SQL, (scope, retry_before, *bounds)),
            (_FAILED_AGGREGATES_SQL, (scope, retry_before, *bounds)),
        ):
            # A zone change leaves stale weeks and months outside the look-back
            # window. Where the store has a zone note, build them too.
            if turn_key is not None and not noted and query in (_PENDING_AGGREGATES_SQL, _FAILED_AGGREGATES_SQL):
                continue
            if time_budget_reached():
                return 0
            rows.extend((kind, start, False) for kind, start in connection.execute(query, params))
        catchup_remaining = store.published_parents if first else set()
        if not first and (after_compaction or turn_key is not None):
            # Check one extra row per query for work beyond this pass's candidate
            # window. Determine eligibility before building so a slow summary
            # cannot leave us doing coverage reads after the deadline.
            params = (scope, today, attempt_cutoff, CATCHUP_FINGERPRINT_GLOB, candidates_per_query + 1)
            queries = (_CATCHUP_DAYS_SQL, _CATCHUP_AGGREGATES_SQL) if turn_key is None else (_CATCHUP_DAYS_SQL,)
            for query in queries:
                if time_budget_reached():
                    return 0
                for index, (kind, start) in enumerate(connection.execute(query, params)):
                    if time_budget_reached():
                        return 0
                    end = _period_end(kind, start, calendar)
                    if end > now or (kind == "day" and not _day_due(connection, config, scope, start, end, now, calendar)):
                        continue
                    catchup_remaining.add((kind, start))
                    if index < candidates_per_query:
                        rows.append((kind, start, True))
        if not first and turn_key is not None and coverage is not None:
            if time_budget_reached():
                return 0
            aggregates = connection.execute(
                _COVERED_AGGREGATES_SQL,
                dict(scope=scope, lower=coverage[0], upper=coverage[1], cutoff=attempt_cutoff,
                     retry_before=retry_before, catchup=CATCHUP_FINGERPRINT_GLOB, limit=candidates_per_query),
            ).fetchall()
            # With a zone note the pending and failed queries above already list the rest.
            rows.extend((kind, start, bool(early)) for kind, start, early in aggregates if early or not noted)
            catchup_remaining.update((kind, start) for kind, start, early in aggregates if early)
        # Materialize before claiming. An open SQLite cursor on the DAG
        # connection could pin an older source snapshot across the claim.
        builds_started = 0
        if first:
            rows = _first_candidates(dag, config, scope, now, cap, candidates_per_query,
                                     turn_key is not None and not noted, coverage, within_budget, lambda: builds_started, calendar)
        elif turn_key is None:
            rows.sort(key=lambda row: (row[0] == "day", row[1]), reverse=True)
        else:
            rows.sort(key=lambda row: _nearest_rollup_first(row, calendar), reverse=True)
        if time_budget_reached():
            return 0
        builders: dict[str, Callable[..., dict[str, object] | None]] = {
            "day": build_day,
            "week": build_week,
            "month": build_month,
        }
        summarization_started = stepped_aside = False

        def summarize(text: str, **kwargs: object) -> tuple[str, int]:
            nonlocal summarization_started, stepped_aside
            nonlocal level, passes, requests, failures, input_tokens_est, output_tokens_est
            if one_slot():
                stepped_aside = True
                raise _OneSlot
            if turn_key is not None and not summarization_started and not _charge_turn_allowance(turn_key):
                source_tokens = kwargs.get("source_tokens")
                raise RollupLevel3NotStored(
                    source_tokens if isinstance(source_tokens, int) else 1,
                    reason="turn allowance withdrawn",
                )
            summarization_started = True
            passes += 1
            outcomes = None
            before = None
            try:
                outcomes = kwargs.get("attempt_outcomes")
                # With one_try, the absence of the list changes where escalation stops.
                if outcomes is None and not kwargs.get("one_try"):
                    outcomes = kwargs["attempt_outcomes"] = []
                if outcomes is not None:
                    before = len(outcomes)
            except Exception:
                pass

            response = None
            # One request can make several model calls: each level and each fallback route.
            guard = kwargs["spend_guard"] = _OneSlotSpendGuard(kwargs.get("spend_guard"), one_slot)
            try:
                response = summarize_with_escalation(text, **kwargs)
                if response[1] == 3 and (guard.refused or one_slot()):
                    stepped_aside = True
                    raise _OneSlot
                return response
            finally:
                # Count the attempts already recorded even if escalation raised.
                try:
                    accepted = 0
                    if response is not None:
                        summary, level = response
                        accepted = int(level in (1, 2))
                    call_requests = accepted
                    if before is not None:
                        call_requests += len(outcomes) - before
                        failures += sum(name in _NO_ANSWER for _, _, name in outcomes[before:])
                    requests += call_requests
                    source_tokens = kwargs.get("source_tokens")
                    if isinstance(source_tokens, int):
                        input_tokens_est += call_requests * int(source_tokens)
                    if accepted:
                        output_tokens_est += int(count_tokens(summary))
                except Exception:
                    pass

        for kind, start, catchup, *observed_attempt in rows:
            # A post-compaction pass can be the only pass covering a new leaf, and one build can take all its time.
            # So a closed week or month that is left asks for the next pass, as a day does. An open one doesn't.
            if not (first or catchup) and kind != "day" and _period_end(kind, start, calendar) > now:
                continue
            if builds_started >= limit:
                if made_progress:
                    request_follow_up()
                return builds_started
            if turn_key is not None and not _remaining_turn_allowance(turn_key):
                break
            if time_budget_reached():
                return builds_started
            if not catchup:
                end = _period_end(kind, start, calendar)
                if end > now or (kind == "day" and not _day_due(connection, config, scope, start, end, now, calendar)):
                    continue
            if time_budget_reached():
                return builds_started
            build_guard: SummarySpendGuard | _ContinuationSpendGuard | None = spend_guard
            if continuation and spend_guard is not None and remaining_at_start != float("inf"):
                build_guard = _ContinuationSpendGuard(spend_guard, 2 * limit)
            if build_guard is not None and not build_guard.allows():
                break
            if not _rollup_route_available(config, circuit_breaker):  # #669: no build while refused
                logger.info("LCM rollup maintenance skipped: summary route refused")
                break
            if catchup:
                catchup_remaining.remove((kind, start))
            if first:
                catchup_remaining.discard((kind, start))
            summarization_started = False
            level = passes = requests = failures = input_tokens_est = output_tokens_est = 0
            build_started_at = None
            try:
                build_started_at = monotonic()
            except Exception:
                pass
            result = builders[kind](
                store,
                dag,
                config,
                scope,
                start,
                summarizer=summarize,
                circuit_breaker=circuit_breaker,
                spend_guard=build_guard,
                attempt_cutoff=observed_attempt[0] if observed_attempt else attempt_cutoff,
                catchup=catchup,
                **({"hermes_home": hermes_home} if kind == "day" else {}),
            )
            # Restores advance catch-up without using a summarization slot.
            made_progress |= result is not None or summarization_started
            unanswered = requests > 0 and failures == requests
            if summarization_started:
                builds_started += 1
                elapsed_ms = 0
                try:
                    if build_started_at is not None:
                        elapsed_ms = int((monotonic() - build_started_at) * 1000)
                except Exception:
                    pass
                try:
                    fields = {
                        "kind": kind, "period": start, "built": "yes" if result is not None else "no",
                        "level": int(level), "passes": int(passes), "requests": int(requests),
                        "input_tokens_est": int(input_tokens_est), "output_tokens_est": int(output_tokens_est),
                        "elapsed_ms": int(elapsed_ms),
                    }
                    logger.info(
                        "LCM rollup build: kind=%s period=%s built=%s level=%d passes=%d requests=%d "
                        "input_tokens_est=%d output_tokens_est=%d elapsed_ms=%d",
                        *fields.values(),
                    )
                    if usage is not None:
                        usage.append(fields)
                except Exception:
                    pass
            if stepped_aside:
                log_one_slot()
                return builds_started
        # The queue of the first-level way ends once the time is over, even if closed periods are left in it.
        if first and time_budget_reached():
            return builds_started
        if made_progress and (
            any(not first or _period_end(kind, start, calendar) <= now for kind, start in catchup_remaining)
            or (rebuilding and rebuild_left())
        ):
            request_follow_up()
        return builds_started
    except Exception:
        logger.debug("LCM temporal rollup maintenance failed", exc_info=True)
        return 0
    finally:
        if store is not None:
            store.close()


_TURN_ALLOWANCE_LIMIT = 256
_TURN_ALLOWANCE_LOCK = Lock()
_TURN_ALLOWANCES: dict[tuple[str, str], int] = {}


def _set_turn_allowance(key: tuple[str, str], count: int) -> None:
    with _TURN_ALLOWANCE_LOCK:
        # A new turn makes this entry the newest, even when replacing a balance.
        _TURN_ALLOWANCES.pop(key, None)
        if count > 0:
            _TURN_ALLOWANCES[key] = count
            if len(_TURN_ALLOWANCES) > _TURN_ALLOWANCE_LIMIT:
                del _TURN_ALLOWANCES[next(iter(_TURN_ALLOWANCES))]


def _remaining_turn_allowance(key: tuple[str, str]) -> int:
    with _TURN_ALLOWANCE_LOCK:
        return _TURN_ALLOWANCES.get(key, 0)


def _charge_turn_allowance(key: tuple[str, str]) -> bool:
    with _TURN_ALLOWANCE_LOCK:
        remaining = _TURN_ALLOWANCES.get(key, 0)
        if remaining == 1:
            del _TURN_ALLOWANCES[key]
        elif remaining > 1:
            _TURN_ALLOWANCES[key] = remaining - 1
        return remaining > 0


_LOOKBACK_LOCK = Lock()
# Inclusive lower and upper bounds, followed by the session's earliest summary day.
_LOOKBACK_COVERAGE: dict[tuple[str, str], tuple[date, date, date]] = {}
_DISCOVERY_DAYS = 31
_DISCOVERY_ROWS = 16
_ONE_DAY = timedelta(days=1)

_AGGREGATE_LAST_DAY_SQL = """
    CASE period_kind
        WHEN 'week' THEN date(period_start, '+6 days')
        ELSE date(period_start, '+1 month', '-1 day')
    END
"""

_MISSING_AGGREGATES_QUERY = f"""
    WITH periods AS (
        SELECT DISTINCT k.kind AS period_kind,
            CASE k.kind
                WHEN 'week' THEN date(d.period_start, 'weekday 0', '-6 days')
                ELSE date(d.period_start, 'start of month')
            END AS period_start
        FROM lcm_rollups d
        CROSS JOIN (SELECT 'week' AS kind UNION ALL SELECT 'month') k
        WHERE d.period_kind = 'day' AND d.scope = :scope
            AND d.period_start BETWEEN :lower AND :upper
            {{day_filter}}
    ), spans AS (
        SELECT *, {_AGGREGATE_LAST_DAY_SQL} AS last_day FROM periods
    )
    SELECT p.period_kind, p.period_start, :scope
    FROM spans p
    WHERE p.period_start >= :lower AND p.last_day <= :upper
        AND NOT EXISTS (
            SELECT 1 FROM lcm_rollups r
            WHERE r.scope = :scope AND r.period_kind = p.period_kind AND r.period_start = p.period_start
        )
    ORDER BY p.last_day DESC, p.period_kind DESC
    LIMIT :limit
"""
_MISSING_AGGREGATES_SQL = _MISSING_AGGREGATES_QUERY.format(day_filter="")
_FIRST_MISSING_AGGREGATES_SQL = _MISSING_AGGREGATES_QUERY.format(day_filter=(
    "AND d.status = 'ready' AND (d.source_fingerprint GLOB 'first:*' "
    "OR d.source_fingerprint GLOB 'catchup:first:*')"
))

_AGGREGATE_CANDIDATES_SQL = f"""
    WITH spans AS (
        SELECT period_kind, period_start, scope, built_at, {_AGGREGATE_LAST_DAY_SQL} AS last_day
        FROM lcm_rollups
        WHERE period_kind IN ('week', 'month') AND scope = :scope
            AND period_start BETWEEN :lower AND :upper
            AND (
                (status = 'stale' AND (built_at IS NULL OR built_at <= :cutoff
                    OR (failed_at IS NULL AND source_fingerprint GLOB :catchup)))
                OR (status = 'failed' AND (failed_at IS NULL OR failed_at <= :retry_before)
                    AND (built_at IS NULL OR built_at <= :cutoff))
            )
    )
    SELECT a.period_kind, a.period_start, COALESCE(a.built_at > :cutoff, 0)
    FROM spans a
    WHERE a.last_day <= :upper
"""
_AGGREGATE_ORDER_SQL = """
    ORDER BY a.last_day DESC, a.period_kind DESC
    LIMIT :limit
"""
_COVERED_AGGREGATES_SQL = _AGGREGATE_CANDIDATES_SQL + """
        AND EXISTS (
            SELECT 1 FROM lcm_rollups d
            WHERE d.scope = a.scope AND d.period_kind = 'day'
                AND d.period_start BETWEEN a.period_start AND a.last_day AND d.status = 'ready'
        )
        AND NOT EXISTS (
            SELECT 1 FROM lcm_rollups d
            WHERE d.scope = a.scope AND d.period_kind = 'day'
                AND d.period_start BETWEEN a.period_start AND a.last_day AND d.status <> 'ready'
        )
""" + _AGGREGATE_ORDER_SQL


def _discover_closed_periods(connection, store, key, today, lookback, within_budget,
                             *, day_candidate=None) -> tuple[str, str] | None:
    scope = key[1]
    yesterday = today - _ONE_DAY
    edge = date.fromordinal(max(1, today.toordinal() - lookback)) if lookback > 0 else date.min
    with _LOOKBACK_LOCK:
        entry = _LOOKBACK_COVERAGE.get(key)
    if entry is None:
        (timestamp,) = connection.execute(
            "SELECT MIN(COALESCE(earliest_at, created_at)) FROM summary_nodes WHERE session_id = ?",
            (scope,),
        ).fetchall()[0]
        if timestamp is None:
            return None
        earliest = store.calendar.day(timestamp)
        lower, upper = today, yesterday
    else:
        lower, upper, earliest = entry
        if (yesterday - upper).days > _DISCOVERY_DAYS or (edge - upper).days > 1 or lower > today:
            # Resume near the present after a gap, keeping the cached summary bound.
            lower, upper = today, yesterday

    floor = max(edge, earliest)
    forward = min(_DISCOVERY_DAYS, max(0, (yesterday - upper).days))
    backward = min(_DISCOVERY_DAYS - forward, max(0, (lower - floor).days))
    days = [upper + n * _ONE_DAY for n in range(1, forward + 1)]
    days.extend(lower - n * _ONE_DAY for n in range(1, backward + 1))
    targets = []
    if days and within_budget():
        existing = {row[0] for row in connection.execute(
            "SELECT period_start FROM lcm_rollups WHERE scope = ? AND period_kind = 'day' "
            "AND (period_start BETWEEN ? AND ? OR period_start BETWEEN ? AND ?)",
            (scope, (lower - backward * _ONE_DAY).isoformat(), lower.isoformat(), upper.isoformat(),
             (upper + forward * _ONE_DAY).isoformat()),
        )}
        for day in days:
            if not within_budget() or len(targets) >= _DISCOVERY_ROWS:
                break
            start = day.isoformat()
            if start not in existing:
                lo, hi = _day_window(store.calendar, day)
                if day_candidate(day) if day_candidate is not None else day_sources(
                    connection, (scope,), lo, hi, cap=_FRONTIER_WORK_LIMIT,
                ).nodes:
                    targets.append(("day", start, scope))
            if day > upper:
                upper = day
            else:
                lower = day
        store.seed_missing(targets)
    if lower <= floor:
        lower = edge  # No summary can have content on the skipped older days.
    bounds = max(edge, lower).isoformat(), min(yesterday, upper).isoformat()
    if len(targets) < _DISCOVERY_ROWS and within_budget():
        missing = connection.execute(
            _FIRST_MISSING_AGGREGATES_SQL if day_candidate is not None else _MISSING_AGGREGATES_SQL,
            dict(scope=scope, lower=bounds[0], upper=bounds[1], limit=_DISCOVERY_ROWS - len(targets)),
        ).fetchall()
        if within_budget():
            store.seed_missing(missing)
    with _LOOKBACK_LOCK:
        _LOOKBACK_COVERAGE.pop(key, None)
        _LOOKBACK_COVERAGE[key] = (lower, upper, earliest)
        if len(_LOOKBACK_COVERAGE) > _TURN_ALLOWANCE_LIMIT:
            del _LOOKBACK_COVERAGE[next(iter(_LOOKBACK_COVERAGE))]
    return bounds


def _nearest_rollup_first(row, calendar) -> tuple[datetime, int]:
    kind, start, _ = row
    return _period_end(kind, start, calendar), ("month", "week", "day").index(kind)
