"""Read-only compaction follow-up that records advisory rule findings."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path

try:
    import fcntl
except ImportError:
    fcntl = None

from . import rule_checker_judge as judge
from .maintenance_scheduler import RuleCheckState
from .readonly_store import open_readonly_connection
from .runtime_identity import _plugin_metadata
from .summary_stamps import summary_zone
from .tokens import count_tokens

logger = logging.getLogger(__name__)

_RUN_TIMEOUT_S = 120.0
_PAUSE_S = 30 * 60
_MAX_FAILURES = 3
_MAX_FINDINGS_BYTES = 50_000_000
_BATCH_SIZE = 50
_MIN_TIER_ONE_EVIDENCE_TOKENS = 2_000
_MAX_ITEM_CHARS = 1_600
_REQUEST_TOKENS = 12_000
_MAX_TIER_ONE_ITEM_TOKENS_WITH_CLIPPING = _REQUEST_TOKENS // 2
# Unmeasured starting values for a chat model on the Hermes auxiliary route.
_THRESHOLDS = {
    "version": "shadow-v2",
    "middle": 0.3,
    "agree": 0.7,
    "one_time": 0.5,
    "standing_replacement": 0.8,
}

_CITATION = re.compile(r"\(#([0-9]+)\)")
_DATE = re.compile(r"\b(?:until|through|ends|ended)\s+(?:on\s+)?([0-9]{4}-[0-9]{2}-[0-9]{2})\b", re.I)
_DATE_CLAUSE_BREAK = re.compile(r"[,;:(]| - ")
_DATE_SUBORDINATOR = re.compile(r"\b(?:after|once|when|since|before|if|unless)\b", re.I)
_BULLET = re.compile(r"^(\s*)(?:[-*+] |[0-9]+[.)] )")
_SENTENCE = re.compile(r"[.!?](?:\s+\(#[0-9]+\))*(?P<separator>\s+)(?!\s|\(#[0-9]+\))")


def _sentences(text: str):
    start = 0
    for match in _SENTENCE.finditer(text):
        yield text[start:match.start("separator")]
        start = match.end()
    if start < len(text):
        yield text[start:]


@dataclass(frozen=True)
class Candidate:
    node_id: int
    position: int
    text: str
    text_hash: str
    cited_ids: tuple[int, ...]
    superseded_by_node_id: int | None

    def end_date(self) -> date | None:
        dates = []
        for clause in _DATE_CLAUSE_BREAK.split(self.text):
            subordinate = _DATE_SUBORDINATOR.search(clause)
            end = subordinate.start() if subordinate else len(clause)
            for match in _DATE.finditer(clause, 0, end):
                try:
                    dates.append(date.fromisoformat(match[1]))
                except ValueError:
                    continue
        return max(dates, default=None)


def _items(summary: str):
    block = []
    bullet_indent = None
    for line in summary.splitlines() + [""]:
        stripped = line.strip()
        marker = _BULLET.match(line)
        if block and (marker or not stripped or (
            bullet_indent is not None and len(line) - len(line.lstrip()) <= bullet_indent
        )):
            text = "\n".join(block)
            if bullet_indent is None:
                yield from _sentences(text)
            else:
                yield text
            block = []
            bullet_indent = None
        if marker:
            bullet_indent = len(marker[1])
        if stripped:
            block.append(stripped)


def _read_nodes(
    database: Path, session_id: str, publications: list[list[int]], limit: "RunLimit",
) -> tuple[dict[int, str], set[int], dict[int, int]]:
    """Read summary text through the last publication and the session's merge references."""
    published = {node_id for batch in publications for node_id in batch}
    with closing(open_readonly_connection(database, timeout=min(1.0, limit.remaining()))) as conn:
        conn.set_progress_handler(lambda: limit.stop.is_set() or time.monotonic() >= limit.deadline, 1000)
        rows = conn.execute(
            "SELECT node_id, CASE WHEN node_id <= ? THEN summary END, source_type, "
            "CASE WHEN source_type = 'nodes' THEN source_ids END FROM summary_nodes "
            "WHERE session_id = ? ORDER BY node_id",
            (max(published), session_id),
        )
        summaries, leaves, superseded_by = {}, set(), {}
        for node_id, summary, source_type, source_ids in rows:
            limit.remaining()
            if summary is not None:
                summaries[node_id] = summary
            if node_id in published and source_type == "messages":
                leaves.add(node_id)
            if source_type == "nodes":
                for source_id in json.loads(source_ids):
                    superseded_by.setdefault(source_id, node_id)
    if not published.issubset(summaries):
        raise judge.JudgeError("published_nodes_missing", "MissingPublishedNodes")
    return summaries, leaves, superseded_by


def _frontier_before(summaries: dict[int, str], superseded_by: dict[int, int], first_id: int) -> dict[int, str]:
    frontier = {}
    for node_id, text in summaries.items():
        if node_id >= first_id:
            break
        if superseded_by.get(node_id, first_id) >= first_id:
            frontier[node_id] = text
    return frontier


def _decision(result: judge.Judgment) -> tuple[bool, bool]:
    scores = result.probabilities
    same, replaced, finished, one_time = (
        scores[key] for key in ("same_matter", "withdrawn_or_replaced", "finished", "one_time_task")
    )
    agree = _THRESHOLDS["agree"]
    near_standing_bar = False
    if one_time < _THRESHOLDS["one_time"]:
        ends = replaced >= _THRESHOLDS["standing_replacement"]
        near_standing_bar = same >= agree and replaced >= agree and not ends
        deciding = (same, replaced, one_time)
    else:
        ends = max(replaced, finished) >= agree
        deciding = (same, replaced, finished, one_time)
    confident = same >= agree and ends
    has_evidence = result.evidence_node_id is not None
    needs_review = (
        near_standing_bar or (confident and not has_evidence)
        or any(_THRESHOLDS["middle"] <= value < agree for value in deciding)
    )
    return confident and has_evidence, needs_review


def _clip(text: str, budget: int) -> str:
    """Clip a summary with the plugin's token counter, keeping its recent end."""
    if count_tokens(text) <= budget:
        return text
    # Bound the search even for text with a very high characters-per-token ratio.
    text = text[-budget * 8:]
    while count_tokens(text) > budget:
        text = text[len(text) // 4 + 1:]
    return text


def _recent_state(nodes: dict[int, str], budget: int, limit: "RunLimit") -> dict[int, str]:
    state = {}
    for node_id in reversed(nodes):
        if budget <= 0:
            break
        limit.remaining()
        text = _clip(nodes[node_id], budget)
        # Charge for JSON escaping as well as the text itself.
        cost = max(count_tokens(text), count_tokens(json.dumps(text, ensure_ascii=False)))
        while text and cost > budget:
            text = text[len(text) // 4 + 1:]
            cost = max(count_tokens(text), count_tokens(json.dumps(text, ensure_ascii=False)))
        if text:
            state[node_id] = text
            budget -= cost
    return dict(reversed(state.items()))


def _prompt_item(text: str) -> str:
    if len(text) <= _MAX_ITEM_CHARS:
        return text
    marker = " [truncated]"
    return text[:_MAX_ITEM_CHARS - len(marker)] + marker


def _second_tier_prompt(
    node_id: int, chain: dict[int, str], evidence_ids: set[int], item: str, limit: "RunLimit",
) -> tuple[dict[int, str], str] | None:
    limit.remaining()
    own = _clip(chain[node_id], _REQUEST_TOKENS // 3)
    state = {node_id: own}
    budget = _REQUEST_TOKENS - count_tokens(judge.build_prompt(2, [own], [item], evidence_positions=[]))
    later = {later_id: chain[later_id] for later_id in sorted(chain) if later_id > node_id}
    while budget > 0 and later:
        full_state = state | _recent_state(later, budget, limit)
        positions = [pos for pos, later_id in enumerate(full_state, 1) if later_id in evidence_ids]
        if not positions:
            break
        full_prompt = judge.build_prompt(2, list(full_state.values()), [item], evidence_positions=positions)
        if count_tokens(full_prompt) <= _REQUEST_TOKENS:
            return full_state, full_prompt
        budget //= 2
    return None


def _json_line(record: dict) -> bytes:
    return (json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _finding_key(record: dict) -> tuple | None:
    verdict, text_hash = record.get("verdict"), record.get("text_hash")
    if not isinstance(text_hash, str):
        return None
    if verdict == "candidate":
        return verdict, text_hash
    node, evidence = record.get("node_id"), record.get("evidence_node_id")
    if (verdict in ("queued", "uncertain", "ended_by_date") and type(node) is int
            and (evidence is None or type(evidence) is int)):
        return verdict, node, text_hash, evidence
    return None


class Findings:
    """Append monthly JSONL with a directory-wide cap and finding index."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._files: dict[Path, tuple[tuple, set[tuple]]] = {}
        self._warned_size_limit = False

    @staticmethod
    def _identity(stat: os.stat_result) -> tuple:
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns

    def at_capacity(self) -> bool:
        return sum(path.stat().st_size for path in self.directory.glob("findings-????-??.jsonl")) >= _MAX_FINDINGS_BYTES

    def append(self, findings: list[dict], run: dict) -> None:
        self.directory.parent.mkdir(mode=0o700, exist_ok=True)
        self.directory.mkdir(mode=0o700, exist_ok=True)
        if fcntl is None:
            self._append_records([], run)
            return
        # Lock the directory so separate writers agree on the combined monthly budget.
        # Avoid holding this lock across store reads or provider calls.
        fd = os.open(self.directory, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._append_records(findings, run)
        finally:
            os.close(fd)

    def _append_records(self, findings: list[dict], run: dict) -> None:
        size = 0
        files = {}
        seen = set()
        for path in self.directory.glob("findings-????-??.jsonl"):
            identity = self._identity(path.stat())
            size += identity[2]
            if size >= _MAX_FINDINGS_BYTES:
                self._size_limit(run)
                return
            cached_identity, keys = self._files.get(path, (None, set()))
            if identity != cached_identity:
                keys = set()
                with path.open("rb") as source:
                    for line in source:
                        try:
                            entry = json.loads(line)
                        except (ValueError, RecursionError):
                            continue  # An interrupted append may leave a partial line.
                        if isinstance(entry, dict) and (key := _finding_key(entry)) is not None:
                            keys.add(key)
            seen.update(keys)
            files[path] = (identity, keys)
        self._files = files
        path = self.directory / f"findings-{run['time'][:7]}.jsonl"
        current = path in files
        separator = b""
        if current and files[path][0][2]:
            with path.open("rb") as source:
                source.seek(-1, os.SEEK_END)
                if source.read(1) != b"\n":
                    separator = b"\n"
        run_line = _json_line(run)
        remaining = _MAX_FINDINGS_BYTES - size - len(separator)
        if len(run_line) > remaining:
            self._size_limit(run)
            return
        capped_line = _json_line({**run, "reason": "size_limit", "error_type": "FindingsSizeLimit"})
        reserve = max(len(run_line), len(capped_line))
        output = [separator]
        new_keys = set()
        for finding in findings:
            key = _finding_key(finding)
            if key in seen:
                continue
            line = _json_line(finding)
            # Reserve enough room to report a partial run if the next line hits the cap.
            if len(line) + reserve > remaining:
                self._size_limit(run)
                run_line = capped_line
                break
            output.append(line)
            remaining -= len(line)
            new_keys.add(key)
            seen.add(key)
        if len(run_line) > remaining:
            return
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "ab") as target:
            target.writelines(output)
            target.write(run_line)
            target.flush()
            identity = self._identity(os.fstat(target.fileno()))
        self._files[path] = (identity, files[path][1] | new_keys if current else new_keys)

    def _size_limit(self, run: dict) -> None:
        run["reason"] = "size_limit"
        run["error_type"] = "FindingsSizeLimit"
        if not self._warned_size_limit:
            logger.warning("LCM rule checker findings size limit reached")
            self._warned_size_limit = True


@lru_cache(maxsize=64)
def _findings(directory: Path) -> Findings:
    return Findings(directory)


@dataclass
class RunLimit:
    stop: threading.Event
    deadline: float
    max_requests: int
    requests: int = 0
    failed_batches: int = 0
    consecutive_failed_batches: int = 0
    skipped_oversize: int = 0
    unjudged: int = 0
    clipped_evidence: set[int] = field(default_factory=set)
    batch_error_type: str | None = None

    def remaining(self) -> float:
        if self.stop.is_set():
            raise judge.JudgeError("retired", None)
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise judge.JudgeError("time_limit", "TimeoutError")
        return remaining

    def record_request(self) -> None:
        self.requests += 1

    def ask(
        self, prompt: str, state: dict[int, str], count: int, model: str, timeout: float,
        evidence_ids: set[int],
    ) -> tuple[list[judge.Judgment], str] | None:
        if self.requests >= self.max_requests:
            raise judge.JudgeError("request_limit", None)
        evidence_nodes = {pos: node_id for pos, node_id in enumerate(state, 1) if node_id in evidence_ids}
        timeout = min(timeout, self.remaining())
        request_hash = judge.fingerprint(prompt, model, timeout)
        try:
            judgments = judge.request(
                prompt, model, timeout, deadline=self.deadline, stop=self.stop,
                count=count, evidence_nodes=evidence_nodes, on_start=self.record_request,
            )
        except judge.JudgeError as exc:
            reason, error_type = exc.args
            if reason in ("judge_failed", "judge_timeout"):
                self.failed_batches += 1
                self.batch_error_type = error_type
            if reason != "judge_failed":
                raise
            self.consecutive_failed_batches += 1
            if self.consecutive_failed_batches == 2:
                raise judge.JudgeError("consecutive_failed_batches", error_type) from None
            return None
        self.consecutive_failed_batches = 0
        return judgments, request_hash


def run_rule_check(
    state: RuleCheckState, database: Path, session_id: str, publications: list[list[int]], model: str,
    timeout_ms: int, max_requests: int, summary_time_zone: str,
) -> None:
    """Read, judge and record ordered compaction passes on the maintenance worker."""
    started = time.monotonic()
    now = datetime.now(timezone.utc)
    model = model.strip()
    common = {
        "time": now.isoformat(),
        "plugin_version": _plugin_metadata().get("version", "unknown"),
        "threshold_version": _THRESHOLDS["version"],
        "model": model,
    }
    run = {
        **common, "type": "run", "reason": None, "error_type": None,
        "counts": dict.fromkeys((
            "candidates", "skipped_nodes", "skipped_oversize", "requests", "failed_batches", "queued", "uncertain",
            "unjudged", "evidence_clipped",
        ), 0),
    }
    counts = run["counts"]
    batch_findings = []
    limit = RunLimit(state.stop, started + _RUN_TIMEOUT_S, max(0, max_requests))
    writer = None
    try:
        database = database.resolve()
        writer = _findings(database.parent / "lcm-rule-check" / database.name)
        if fcntl is None:
            raise judge.JudgeError("locking_unavailable", None)
        if writer.at_capacity():
            raise judge.JudgeError("size_limit", "FindingsSizeLimit")
        if started < state.paused_until:
            raise judge.JudgeError("failure_pause", None)
        summaries, leaves, superseded_by = _read_nodes(database, session_id, publications, limit)
        today = now.astimezone(summary_zone(summary_time_zone)).date()
        judge_batches = []
        # A spent judge budget must not skip date findings from later publications.
        for batch in publications:
            first_id = min(batch)
            frontier = _frontier_before(summaries, superseded_by, first_id)
            new = {node_id: summaries[node_id] for node_id in sorted(batch) if node_id in leaves}
            findings = []
            batch_findings.append(findings)
            pending = _collect_candidates(
                frontier, superseded_by, today, bool(model), bool(new), limit, common, counts, findings,
            )
            if pending:
                judge_batches.append((first_id, new, pending, findings))
                limit.unjudged += len(pending)
        for first_id, new, pending, findings in judge_batches:
            chain = _frontier_before(summaries, superseded_by, first_id) | new
            _judge_candidates(pending, chain, new, model, max(1, timeout_ms) / 1000, limit, common, findings)
    except judge.JudgeError as exc:
        run["reason"], run["error_type"] = exc.args
    except sqlite3.Error as exc:
        try:
            limit.remaining()
        except judge.JudgeError as stopped:
            run["reason"], run["error_type"] = stopped.args
        else:
            run.update(reason="read_failed", error_type=type(exc).__name__)
    except Exception as exc:
        run.update(reason="check_failed", error_type=type(exc).__name__)
    if limit.failed_batches:
        if run["reason"] is None:
            run["reason"] = "judge_failed"
        if run["error_type"] is None:
            run["error_type"] = limit.batch_error_type
    if not model and run["reason"] is None:
        run["reason"] = "no_model"
    counts["requests"] = limit.requests
    counts["failed_batches"] = limit.failed_batches
    counts["skipped_oversize"] = limit.skipped_oversize
    counts["unjudged"] = limit.unjudged
    counts["evidence_clipped"] = len(limit.clipped_evidence)
    findings = [finding for batch in batch_findings for finding in batch]
    for finding in findings:
        verdict = finding["verdict"]
        if verdict in ("queued", "uncertain"):
            counts[verdict] += 1
    run["duration_ms"] = round((time.monotonic() - started) * 1000)
    try:
        if writer is not None:
            writer.append(findings, run)
    except Exception as exc:
        logger.warning("LCM rule checker could not append findings (%s)", type(exc).__name__)
        run.update(reason="write_failed", error_type=type(exc).__name__)
    state.status = {"last_run_at": run["time"], "counts": counts, "last_error_type": run["error_type"],
                   "last_run_reason": run["reason"]}
    if run["error_type"] and run["reason"] not in ("failure_pause", "size_limit"):
        state.failures += 1
        if state.failures >= _MAX_FAILURES and started >= state.paused_until:
            state.failures = 0
            state.paused_until = time.monotonic() + _PAUSE_S
            logger.warning("LCM rule checker paused for 30 minutes after three failed runs")
    elif run["reason"] != "failure_pause":
        state.failures = 0


def _collect_candidates(
    frontier: dict[int, str], superseded_by: dict[int, int], today: date, use_model: bool, has_evidence: bool,
    limit: RunLimit, common: dict, counts: dict, findings: list[dict],
) -> list[Candidate]:
    pending = []
    for node_id, text in frontier.items():
        limit.remaining()
        has_citation = False
        for position, item in enumerate(_items(text), start=1):
            limit.remaining()
            ids = tuple(dict.fromkeys(int(value) for value in _CITATION.findall(item)))
            if not ids:
                continue
            has_citation = True
            counts["candidates"] += 1
            candidate = Candidate(node_id, position, item, hashlib.sha256(item.encode()).hexdigest(), ids,
                                  superseded_by.get(node_id))
            end = candidate.end_date()
            if end is not None and end < today:
                findings.append(_finding(common, candidate, "ended_by_date", evidence=node_id))
            elif use_model and has_evidence:
                pending.append(candidate)
            if not use_model and has_evidence:
                findings.append(_finding(common, candidate, "candidate"))
        if not has_citation:
            counts["skipped_nodes"] += 1
    return pending


def _finding(
    common: dict, candidate: Candidate, verdict: str, *, evidence: int | None = None,
    first: judge.Judgment | None = None, second: judge.Judgment | None = None,
    first_hash: str | None = None, second_hash: str | None = None,
    second_failure: str | None = None,
) -> dict:
    return {
        **common, "type": "finding", "verdict": verdict, "node_id": candidate.node_id,
        "superseded_by_node_id": candidate.superseded_by_node_id,
        "position": candidate.position, "text": candidate.text, "text_hash": candidate.text_hash,
        "cited_message_ids": candidate.cited_ids, "evidence_node_id": evidence,
        "tier_1_evidence_node_id": first.evidence_node_id if first else None,
        "tier_2_evidence_node_id": second.evidence_node_id if second else None,
        "tier_1_probabilities": first.probabilities if first else None,
        "tier_2_probabilities": second.probabilities if second else None,
        "tier_1_request_fingerprint": first_hash, "tier_2_request_fingerprint": second_hash,
        "tier_2_failed": second_failure is not None, "tier_2_failure_reason": second_failure,
    }


def _first_tier_prompt(
    new: dict[int, str], items: list[str], limit: RunLimit,
) -> tuple[dict[int, str], str] | None:
    limit.remaining()
    base_cost = count_tokens(judge.build_prompt(1, [], items))
    budget = _REQUEST_TOKENS - base_cost
    if budget < _MIN_TIER_ONE_EVIDENCE_TOKENS:
        return None
    state = dict(reversed(new.items()))
    prompt = judge.build_prompt(1, list(state.values()), items)
    if count_tokens(prompt) <= _REQUEST_TOKENS:
        return state, prompt

    item_cost = base_cost - count_tokens(judge.build_prompt(1, [], []))
    if item_cost > _MAX_TIER_ONE_ITEM_TOKENS_WITH_CLIPPING:
        return None
    while budget > 0:
        state = dict(reversed(_recent_state(new, budget, limit).items()))
        prompt = judge.build_prompt(1, list(state.values()), items)
        excess = count_tokens(prompt) - _REQUEST_TOKENS
        if excess <= 0:
            return state, prompt
        budget -= excess
    return None


def _judge_candidates(
    pending: list[Candidate], chain: dict[int, str], new: dict[int, str], model: str, timeout: float,
    limit: RunLimit, common: dict, findings: list[dict],
) -> None:
    offset = 0
    evidence_ids = set(new)
    while offset < len(pending):
        if limit.requests >= limit.max_requests:
            raise judge.JudgeError("request_limit", None)
        batch = pending[offset:offset + _BATCH_SIZE]
        items = [_prompt_item(candidate.text) for candidate in batch]
        while True:
            prepared = _first_tier_prompt(new, items, limit)
            if prepared is not None or len(items) == 1:
                break
            items = items[:len(items) // 2]
        offset += len(items)
        if prepared is None:
            limit.skipped_oversize += len(items)
            continue
        state, prompt = prepared
        requests = limit.requests
        try:
            result = limit.ask(prompt, state, len(items), model, timeout, evidence_ids)
        finally:
            if limit.requests > requests:
                limit.unjudged -= len(items)
                limit.clipped_evidence.update(node_id for node_id, text in new.items() if state.get(node_id) != text)
        if result is None:
            continue
        first, first_hash = result
        _second_opinions(batch, first, first_hash, chain, evidence_ids, model, timeout, limit, common, findings)


def _second_opinions(
    batch: list[Candidate], first: list[judge.Judgment], first_hash: str, chain: dict[int, str],
    evidence_ids: set[int], model: str, timeout: float, limit: RunLimit, common: dict, findings: list[dict],
) -> None:
    failure = None
    for candidate, judgment in zip(batch, first):
        queued, middle = _decision(judgment)
        if not (queued or middle):
            continue
        second, second_hash, reason = None, None, None
        if failure is None:
            try:
                if limit.requests >= limit.max_requests:
                    raise judge.JudgeError("request_limit", None)
                prepared = _second_tier_prompt(candidate.node_id, chain, evidence_ids, _prompt_item(candidate.text),
                                               limit)
                if prepared is None:
                    limit.skipped_oversize += 1
                    reason = "oversize"
                else:
                    state, prompt = prepared
                    result = limit.ask(prompt, state, 1, model, timeout, evidence_ids)
                    if result is None:
                        reason = "judge_failed"
                    else:
                        answers, second_hash = result
                        second = answers[0]
            except Exception as exc:
                failure = exc
        if failure is not None:
            reason = failure.args[0] if isinstance(failure, judge.JudgeError) else "check_failed"
        verdict = "queued" if queued and second is not None and _decision(second)[0] else "uncertain"
        findings.append(_finding(
            common, candidate, verdict, evidence=judgment.evidence_node_id or (second and second.evidence_node_id),
            first=judgment, second=second, first_hash=first_hash, second_hash=second_hash, second_failure=reason,
        ))
    if failure is not None:
        raise failure
