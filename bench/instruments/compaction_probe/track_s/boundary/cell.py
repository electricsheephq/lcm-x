"""Build and score the offline Track S day-boundary cell."""

import argparse
import importlib
import importlib.util
import json
import re
import sys
from collections import Counter
from datetime import UTC, date, datetime, time, timedelta
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from .material import EVENT_ID, REPLAY_WRITE_TIME, make_material

TOOLS = ("lcm_grep", "lcm_recall", "lcm_recent")
LEVELS = ("raw", "compacted")
BAD = {"split", "wrong", "unusable"}
TESTED_OUTCOME_ORDER = ("exact", "split", "wrong")
REFERENCE_GAPS = ("reference_vacuous", "reference_incomplete", "reference_truncated")
QUERY = "Deployed"
SEARCH_ARGS = {
    "lcm_grep": dict(query=QUERY, limit=100, mode="full_text", content_scope="history"),
    "lcm_recall": dict(query=QUERY, limit=25),
}
SHOWN_MESSAGE = re.compile(r"#(\d+) \d\d:\d\d (?!tools: )\w+: ")  # A message line of lcm_recent, by store id.
READ_TIME = datetime(2026, 12, 5, 12, tzinfo=UTC)
CELL_KEYS = ("store", "shape", "level", "day", "tool", "rollups")
RECENT_PENDING = "lcm_recent PENDING the local-day setting"


class FixtureClock:
    def __init__(self):
        self.timestamp = 0.0

    def now(self):
        return self.timestamp


class ReadDateTime(datetime):
    @classmethod
    def now(cls, tz=None):
        return READ_TIME.astimezone(tz) if tz else READ_TIME.replace(tzinfo=None)


def _load_checkout():
    # Match the other Track S benches' package alias without running plugin init.
    root = Path(__file__).resolve().parents[5]
    if "hermes_lcm" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "hermes_lcm", root / "__init__.py", submodule_search_locations=[str(root)],
        )
        sys.modules["hermes_lcm"] = importlib.util.module_from_spec(spec)
    if Path(sys.modules["hermes_lcm"].__path__[0]).resolve() != root:
        raise RuntimeError("Boundary cell must load the product from this checkout")
    standalone = importlib.import_module("hermes_lcm.benchmarking.standalone")
    standalone.ensure_agent_context_engine_importable()


def _summary_reply(known_ids, prompt, _max_tokens, **_kwargs):
    source = prompt.split("\nCONTENT:\n", 1)[-1].split("\n\nUNTRUSTED TOPICAL DATA", 1)[0]
    ids = ", ".join(sorted(known_ids.intersection(EVENT_ID.findall(source))))
    return f"Deployed ledger: {ids or 'routine samples'}.\nExpand for details about: deployments"


def _census(rows, source, replay):
    roles = {}
    event_time = None
    if len(rows) != len(source):
        raise AssertionError(f"Expected {len(source)} durable rows, got {len(rows)}")
    for row, message in zip(rows.values(), source):
        role = message["role"]
        if row["role"] != role:
            raise AssertionError(f"Store row {row['store_id']} has role {row['role']}, expected {role}")
        # Each synthetic turn starts with a timestamped user row. Keep its
        # event time as gold for the untimed assistant and tool rows.
        event_time = message.get("timestamp", event_time)
        observed = row["observed_at"]
        write_time = REPLAY_WRITE_TIME if replay else event_time
        if row["timestamp"] != write_time:
            raise RuntimeError(f"Fake store clock missed row {row['store_id']}: {row['timestamp']} != {write_time}")
        counts = roles.setdefault(role, dict(rows=0, write_time_matches=0, observed_at_set=0,
                                             observed_at_equals_event_time=0))
        counts["rows"] += 1
        counts["write_time_matches"] += 1
        counts["observed_at_set"] += observed is not None
        counts["observed_at_equals_event_time"] += observed is not None and observed == event_time
    return roles


def _summary_census(nodes, rows):
    by_id = {node.node_id: node for node in nodes}

    def descendant_rows(node):
        if node.source_type == "messages":
            return set(node.source_ids)
        return set().union(*(descendant_rows(by_id[child]) for child in node.source_ids))

    output = []
    for node in nodes:
        source_rows = sorted(descendant_rows(node))
        observed = [rows[store_id]["observed_at"] for store_id in source_rows]
        times = [value for value in observed if value is not None]
        output.append({
            "id": node.node_id, "depth": node.depth, "source_type": node.source_type,
            "source_ids": node.source_ids, "source_rows": source_rows,
            "write_span": [node.earliest_at, node.latest_at],
            "event_span": [min(times), max(times)] if times else None,
            "null_sources": len(observed) - len(times), "event_ids": sorted(set(EVENT_ID.findall(node.summary))),
        })
    return output


def _build(engine, fixture, level, clock, host_call):
    view = []
    messages = fixture["messages"]
    for offset in range(0, len(messages), 4):
        turn = messages[offset:offset + 4]
        clock.timestamp = REPLAY_WRITE_TIME if fixture["shape"] else turn[0]["timestamp"]
        view.extend(turn)
        engine.ingest(view)
    if level == "compacted":
        first = host_call(engine, view)
        if not first.compressed:
            raise AssertionError(f"{fixture['store']}: the compacted build never invoked compression")
        if fixture["store"] == "BKK":
            # The first sweep can spend its pass budget on leaves. Let the next
            # host cycle condense the prefix with the configured two-node fan-in.
            host_call(engine, first.view)
        if not engine.drain_rollup_maintenance(10) or not engine.drain_embedding_maintenance(10):
            raise RuntimeError("Boundary cell maintenance did not drain")
    rows = {row["store_id"]: row for row in engine._store.get_session_messages(engine.current_session_id)}
    roles = _census(rows, fixture["messages"], fixture["shape"])
    summaries = _summary_census(engine._dag.get_session_nodes(engine.current_session_id), rows)
    return rows, roles, summaries


def day_bounds(day, zone):
    """Inclusive zoned ISO bounds for a date, with independent endpoint offsets."""
    local_day = date.fromisoformat(day)
    tz = ZoneInfo(zone)
    start = datetime.combine(local_day, time(), tz)
    end = datetime.combine(local_day + timedelta(days=1), time(), tz).astimezone(UTC) - timedelta(seconds=1)
    return start.isoformat(), end.astimezone(tz).isoformat()


def _timestamps(bounds):
    return tuple(datetime.fromisoformat(value).timestamp() for value in bounds)


def _tool_rows(response, tool):
    if tool == "lcm_recent":
        return response.get("sections", [])
    return response.get("results" if tool == "lcm_grep" else "hits", [])


def _text(row):
    return " ".join(str(row[key]) for key in ("content", "snippet", "match", "summary") if row.get(key))


def _recent_reasons(response):
    provenance = response.get("provenance", {})
    return list(dict.fromkeys(filter(None, [
        response.get("fallback_reason"), provenance.get("fallback_reason"),
        *(section.get("rollup_miss") for section in response.get("sections", [])),
        *response.get("incomplete_reasons", []),
        *(item.get("reason") for item in response.get("unknown_ranges", [])),
    ])))


def score_raw(response, tool, rows, gold, traps, *, day_has_rows=True):
    """Score only returned raw evidence, resolving recent's textless handles and the messages it shows by store id."""
    text = []
    handles = set()
    for row in _tool_rows(response, tool):
        if tool == "lcm_recent":
            handles.update(row.get("uncovered", {}).get("store_ids", []))
            if row.get("store_id") is not None:
                handles.add(row["store_id"])
            handles.update(int(shown[1]) for shown in map(SHOWN_MESSAGE.match, row.get("messages", [])) if shown)
        elif row.get("node_id") is None:
            text.append(_text(row))
    text.extend(rows[handle]["content"] for handle in sorted(handles) if handle in rows)
    hits = [set(EVENT_ID.findall(value)) for value in text]
    known = gold | traps
    returned = set().union(*hits) & known
    missing, extra = gold - returned, returned & traps
    gold_rows = sum(bool(hit & gold) for hit in hits)
    trap_rows = sum(bool(hit & traps) for hit in hits)
    reason = None
    if not returned:
        if tool == "lcm_recent" and day_has_rows:
            outcome = "unusable"
            reason = "; ".join(_recent_reasons(response)) or (
                "uncovered handles carry no event IDs" if handles else "response exposes no message handles"
            )
        else:
            outcome = "empty"
    elif trap_rows > gold_rows:
        outcome = "wrong"
    elif missing or extra:
        outcome = "split"
    else:
        outcome = "exact"
    return dict(outcome=outcome, gold=sorted(gold), returned=sorted(returned), missing=sorted(missing),
                traps=sorted(traps), extra=sorted(extra), gold_rows=gold_rows, trap_rows=trap_rows,
                handles=sorted(handles), reason=reason)


def _summary_hits(response, tool, rollup_sources):
    if tool == "lcm_recent":
        yield {}, {lead["node_id"] for lead in response.get("leads", [])}
    for row in _tool_rows(response, tool):
        keys = set()
        if row.get("node_id") is not None:
            keys.add(row["node_id"])
        keys.update(lead["node_id"] for lead in row.get("leads", []))
        for more in row.get("more_node_ids", {}).values():
            keys.update(more)
        if rollup_sources and row.get("rollup_id") is not None:
            keys.update(rollup_sources.get(row["rollup_id"], []))
        yield row, keys


def _covered_by_children(summary, catalog, returned, window):
    """Check whether returned descendants cover the parent's span within the day."""
    parent_start, parent_end = summary["event_span"]
    start, end = max(window[0], parent_start), min(window[1], parent_end)
    descendants = list(summary["source_ids"])
    spans = []
    while descendants:
        key = descendants.pop()
        child = catalog[key]
        if key in returned and child["event_span"]:
            spans.append(child["event_span"])
        elif child["depth"] >= 1:
            descendants.extend(child["source_ids"])
    for low, high in sorted(spans):
        if low > start:
            return False
        if high >= end:
            return True
        start = max(start, high)
    return False


def score_summaries(response, tool, summaries, window, rollup_sources=None, *,
                    reference_ids, reference_truncated=False):
    """Score day overlap against the tool's reference set and retain carried IDs."""
    start, end = window
    catalog = {summary["id"]: summary for summary in summaries}
    overlapping = {key for key, summary in catalog.items()
                   if summary["event_span"] and summary["event_span"][0] <= end and summary["event_span"][1] >= start}
    expected = overlapping & reference_ids
    returned = set()
    straddled, contained, event_ids = set(), set(), set()
    for row, keys in _summary_hits(response, tool, rollup_sources):
        returned.update(keys)
        text_ids = set(EVENT_ID.findall(_text(row)))
        if keys or tool == "lcm_recent" or row.get("type") == "summary" or row.get("kind") == "summary":
            event_ids.update(text_ids)
        for key in keys:
            summary = catalog.get(key, {})
            ids = text_ids.intersection(summary.get("event_ids", text_ids))
            span = summary.get("event_span")
            if span and key in overlapping and (span[0] < start or span[1] > end):
                straddled.update(ids)
            else:
                contained.update(ids)
    missing, extra = expected - returned, returned - overlapping
    unreferenced = (returned & overlapping) - reference_ids
    covered = {key for key in missing if catalog[key].get("depth", 0) >= 1
               and _covered_by_children(catalog[key], catalog, returned, window)}
    missing -= covered
    relation = "equal"
    if missing and extra:
        relation = "missing and extra"
    elif missing:
        relation = "missing"
    elif extra:
        relation = "extra"
    elif unreferenced:
        relation = "reference_incomplete"
    elif not expected:
        relation = "reference_vacuous"
    elif reference_truncated:
        relation = "reference_truncated"
    if not missing and not extra:
        outcome = "exact" if relation == "equal" else relation
    elif len(extra) > len(returned & overlapping):
        outcome = "wrong"
    else:
        outcome = "split"
    return dict(outcome=outcome, relation=relation, gold=sorted(expected), returned=sorted(returned),
                missing=sorted(missing), extra=sorted(extra), covered_by_children=sorted(covered),
                carried=sorted(straddled - contained),
                event_ids=sorted(event_ids), reference_vacuous=not expected,
                reference_incomplete=bool(unreferenced), reference_truncated=reference_truncated,
                unreferenced=sorted(unreferenced))


def combine_outcomes(raw, summary):
    """Combine raw evidence with tested summaries or known out-of-day hits."""
    if any(summary.get(flag) for flag in REFERENCE_GAPS):
        # With extras, the summary outcome depends only on the ratio of
        # returned out-of-day to in-day summaries, regardless of missing gold.
        if not summary["extra"] or raw == "unusable":
            return raw
    outcome = summary["outcome"]
    if raw in ("split", "wrong"):
        return max(raw, outcome, key=TESTED_OUTCOME_ORDER.index)
    return outcome


def _call(engine, tool, args):
    response = json.loads(engine.handle_tool_call(tool, args))
    if not isinstance(response, dict) or "error" in response:
        raise RuntimeError(f"{tool} {args} returned {response}")
    return response


def _reference_truncated(response, tool, limit):
    returned = len(_tool_rows(response, tool))
    total_key = "total_sections" if tool == "lcm_recent" else "total_results"
    return (returned >= limit or response.get(total_key, returned) > returned
            or bool(response.get("has_more") or response.get("truncated") or response.get("response_cap_truncated")))


def _rollup_sources(engine, level):
    sources = {}
    if level == "compacted":
        for rollup_id, node_id in engine._dag.connection.execute(
            "SELECT rollup_id, node_id FROM lcm_rollup_sources",
        ):
            sources.setdefault(rollup_id, []).append(node_id)
    return sources


def _local_recent(engine, fixture, level, rollups_off, patch, limit):
    """Arm S: lcm_recent with LCM_LOCAL_DAYS on in the fixture's zone, after its rollups are rebuilt."""
    responses, references = {}, {}
    with patch.context() as setting:
        setting.setattr(engine._config, "local_days", True)
        setting.setattr(engine._config, "summary_time_zone", fixture["zone"])
        previous = None
        for _ in range(50):
            engine._schedule_rollup_maintenance(engine.current_session_id)
            if not engine.drain_rollup_maintenance(10):
                raise RuntimeError("Boundary cell local-day maintenance did not drain")
            state = engine._dag.connection.execute(
                "SELECT period_kind, period_start, status FROM lcm_rollups ORDER BY 1, 2").fetchall()
            if state == previous:
                break
            previous = state
        sources = _rollup_sources(engine, level)
        for rollups in (True, False):
            setting.setattr(engine._config, "temporal_rollups_enabled", rollups or rollups_off)
            responses[rollups] = {
                day: _call(engine, "lcm_recent", {"period": f"date:{day}", "limit": 25}) for day in fixture["days"]
            }
            full = [_call(engine, "lcm_recent", {"period": f"date:{day}", "limit": limit}) for day in fixture["days"]]
            references[rollups] = (
                {key for response in full for _, keys in _summary_hits(response, "lcm_recent", sources) for key in keys},
                limit, any(_reference_truncated(response, "lcm_recent", limit) for response in full),
            )
    return responses, references, sources


def _arms(engine, fixture, level, rows, summaries, rollups_off, patch):
    from hermes_lcm import tools

    reference_limits = {
        "lcm_grep": tools._LCM_GREP_HARD_LIMIT_CAP,
        "lcm_recall": tools._LCM_RECALL_LIMIT_CAP,
        "lcm_recent": tools._LCM_RECENT_HARD_LIMIT_CAP,
    }
    rollup_sources = _rollup_sources(engine, level)
    variants = [("lcm_grep", None), ("lcm_recall", None), ("lcm_recent", True), ("lcm_recent", False)]
    recent_responses = {}
    references = {}
    for tool, rollups in variants:
        limit = reference_limits[tool]
        if tool == "lcm_recent":
            with patch.context() as setting:
                setting.setattr(engine._config, "temporal_rollups_enabled", rollups or rollups_off)
                recent_responses[rollups] = {
                    day: _call(engine, tool, {"period": f"date:{day}", "limit": 25}) for day in fixture["days"]
                }
                responses = [_call(engine, tool, {"period": f"date:{day}", "limit": limit}) for day in fixture["days"]]
        else:
            responses = [_call(engine, tool, dict(SEARCH_ARGS[tool], limit=limit))]
        reference_ids = {key for response in responses
                         for _, keys in _summary_hits(response, tool, rollup_sources) for key in keys}
        truncated = any(_reference_truncated(response, tool, limit) for response in responses)
        references[tool, rollups] = reference_ids, limit, truncated
    # Read the UTC arms first: turning local days on moves the store's rollups to the fixture's zone.
    local_responses, local_references, local_sources = _local_recent(
        engine, fixture, level, rollups_off, patch, reference_limits["lcm_recent"])
    for day in fixture["days"]:
        gold = {event["id"] for event in fixture["events"] if event["day"] == day}
        traps = {event["id"] for event in fixture["events"]} - gold
        local = day_bounds(day, fixture["zone"])
        windows = {"U": tuple(value.replace("+00:00", "Z") for value in day_bounds(day, "Etc/UTC")), "L": local}
        for tool, rollups in variants:
            arms = {}
            for arm, bounds in (*windows.items(), ("S", local)):
                reference_ids, limit, truncated = references[tool, rollups]
                sources = rollup_sources
                if tool == "lcm_recent":
                    if arm == "L":
                        arms[arm] = {"outcome": "NOT_EXPRESSIBLE"}
                        continue
                    response = recent_responses[rollups][day]
                    if arm == "S":
                        response = local_responses[rollups][day]
                        (reference_ids, limit, truncated), sources = local_references[rollups], local_sources
                else:
                    search_bounds = (day, day) if arm == "S" else bounds
                    args = dict(SEARCH_ARGS[tool], time_from=search_bounds[0], time_to=search_bounds[1])
                    with patch.context() as setting:
                        if arm == "S":
                            setting.setattr(engine._config, "local_days", True)
                            setting.setattr(engine._config, "summary_time_zone", fixture["zone"])
                        response = _call(engine, tool, args)
                low, high = _timestamps(bounds)
                row_time = "observed_at" if tool == "lcm_recent" and fixture["shape"] else "timestamp"
                has_rows = level == "raw" and any(
                    stamp is not None and low <= stamp <= high for stamp in (row[row_time] for row in rows.values())
                )
                raw = score_raw(response, tool, rows, gold, traps, day_has_rows=has_rows)
                score = {"outcome": raw["outcome"], "raw": raw, "bounds": bounds}
                if level == "compacted":
                    scored = score_summaries(response, tool, summaries, _timestamps(local), sources,
                                             reference_ids=reference_ids, reference_truncated=truncated)
                    scored["carried"] = sorted(set(scored["carried"]) - set(raw["returned"]))
                    score.update(summaries=scored, outcome=combine_outcomes(raw["outcome"], scored))
                if tool == "lcm_recent":
                    score.update(served=response.get("mode", "summaries_and_messages"), reasons=_recent_reasons(response),
                                 coverage=response.get("coverage"))
                if arm == "S":
                    score["reference_truncated"] = truncated
                    if tool != "lcm_recent":
                        score["bounds"] = search_bounds
                arms[arm] = score
            reference_ids, limit, truncated = references[tool, rollups]
            yield dict(store=fixture["store"], shape=fixture["shape"], level=level,
                       day=day, tool=tool, rollups=rollups, reference_ids=sorted(reference_ids),
                       reference_limit=limit, reference_truncated=truncated, arms=arms)


def _local_arm(cell):
    setting_available = cell["arms"].get("S", {}).get("outcome", "NOT_BUILT") != "NOT_BUILT"
    return "S" if cell["tool"] == "lcm_recent" or setting_available else "L"


def pass_rule(cells):
    """Apply the ruling by tool and level, retaining every failure and pending cell."""
    failures, pending = [], []
    gaps = {flag: [] for flag in REFERENCE_GAPS}
    summary_tested = {}
    evaluated_tools = set()
    for cell in cells:
        key = {field: cell.get(field) for field in CELL_KEYS}
        arms = cell["arms"]
        local_arm = _local_arm(cell)
        for arm, score in arms.items():
            if (summary := score.get("summaries")) is None:
                continue
            flags = [flag for flag in REFERENCE_GAPS if summary.get(flag)]
            for flag in flags:
                gaps[flag].append(dict(key, arm=arm))
            if not key["shape"] and arm in {"U", local_arm}:
                group = (cell["tool"], arm)
                summary_tested[group] = summary_tested.get(group, False) or not flags
        if key["shape"]:
            continue
        u = arms["U"]["outcome"]
        local = arms[local_arm]["outcome"]
        if local == "NOT_BUILT":
            pending.append({**key, "outcome": "PENDING"})
            continue
        evaluated_tools.add(cell["tool"])
        failed_rules = []
        if (u in BAD or u == "empty") and local != "exact":
            failed_rules.append("i")
        if u == "exact" and local not in {"exact", "NOT_EXPRESSIBLE"}:
            failed_rules.append("ii")
        if cell["store"] == "UTC" and (u != "exact" or local != "exact"):
            failed_rules.append("iii")
        failures.extend(dict(key, rule=rule, U=u, local_arm=local_arm, local=local) for rule in failed_rules)
    untested = [dict(tool=tool, arm=arm) for (tool, arm), tested in sorted(summary_tested.items()) if not tested]
    untested_tools = {item["tool"] for item in untested}
    verdict = "FAIL" if failures else "PASS"
    if not failures and (pending or untested):
        labels = [f"{tool} ({'rows; summaries UNTESTED' if tool in untested_tools else 'rows and summaries'})"
                  for tool in TOOLS if tool in evaluated_tools]
        verdict = "PASS on " + " and ".join(labels)
        if pending:
            verdict += "; " + RECENT_PENDING
    summary_level = (f"summary level: {len(gaps['reference_vacuous'])} cells vacuous, "
                     f"{len(gaps['reference_incomplete'])} incomplete, "
                     f"{len(gaps['reference_truncated'])} truncated (listed)")
    return dict(verdict=verdict, failures=failures, pending=pending, summary_level=summary_level,
                summary_untested=untested, **gaps)


def _replay_result(cells, shape):
    applicable = [cell for cell in cells if cell["shape"] == shape and cell["tool"] != "lcm_recent"]
    failures = [
        {**{field: cell[field] for field in CELL_KEYS}, "outcome": cell["arms"]["L"]["outcome"]}
        for cell in applicable if cell["arms"]["L"]["outcome"] != "exact"
    ]
    result = {"verdict": "PASS" if not failures else "EXPECTED_FAIL" if shape == "timed" else "FAIL",
              "failures": failures}
    if shape == "untimed":
        result["issue"] = 1978
    return result


def _recent_replay(cells, shape):
    """Arm S outcomes of lcm_recent on the replay stores. They are reported; no rule scores them."""
    return dict(Counter(cell["arms"]["S"]["outcome"] for cell in cells
                        if cell["shape"] == shape and cell["tool"] == "lcm_recent"))


def _check_local_day_fields(field_names):
    for name in field_names:
        # With local_days pinned to False (below) the display zone alone leaves day boundaries at UTC. Arm S opts in.
        if name == "summary_time_zone":
            continue
        if re.search(r"(?:^|_)(?:time_?zone|tz)(?:_|$)", name):
            raise RuntimeError(f"Local-day config field {name!r} exists; arm S needs a design decision")


def _offline_report(scratch, seed):
    _load_checkout()
    from hermes_lcm import recent, rollup_builder, store
    from hermes_lcm.command import _embedding_warmup_text
    from hermes_lcm.config import LCMConfig
    from pytest import MonkeyPatch

    from tests.behaviour.voyage_stub import VoyageStub
    from tests.harness import ScriptedSummarizer, engine_context, host_call, pin_char_counter

    _check_local_day_fields(LCMConfig.__dataclass_fields__)
    cells, builds = [], []
    with MonkeyPatch.context() as patch:
        patch.setenv("HERMES_HOME", str(scratch / "host"))
        with patch.context() as setting:
            setting.setenv("LCM_TEMPORAL_ROLLUPS_ENABLED", "false")
            env_config = LCMConfig.from_env()
            rollups_off = env_config.temporal_rollups_enabled
        summary_settings = {
            "time_zone": env_config.summary_time_zone,
            "input_stamps": env_config.summary_input_stamps,
            "coverage_line": env_config.summary_coverage_line,
        }
        pin_char_counter(patch)
        clock = FixtureClock()
        patch.setattr(store, "time", SimpleNamespace(time=clock.now, perf_counter=perf_counter))
        patch.setattr(recent, "datetime", ReadDateTime)
        patch.setattr(rollup_builder, "datetime", ReadDateTime)
        for fixture in make_material(seed):
            summarize = partial(_summary_reply, {event["id"] for event in fixture["events"]})
            ScriptedSummarizer(mode="scripted", fn=summarize).install(patch)
            for level in LEVELS:
                compacted = level == "compacted"
                name = "-".join(filter(None, (fixture["store"], fixture["shape"], level)))
                with VoyageStub().installed(), engine_context(
                    scratch / name, session_id=name, conversation_id=name, window=200_000,
                    context_threshold=0.001 if compacted else 0.99,
                    absolute_threshold_tokens=150 if fixture["shape"] and compacted else 0,
                    leaf_chunk_tokens=300 if fixture["shape"] else 6000, fresh_tail_count=4,
                    condensation_fanin=2 if fixture["store"] == "BKK" else 4,
                    incremental_max_depth=1 if fixture["store"] == "BKK" else 0,
                    summary_prefix_target_tokens=187 if fixture["store"] == "BKK" else 75,
                    l3_truncate_tokens=24,
                    large_output_externalization_enabled=False, temporal_rollups_enabled=True,
                    local_days=False,  # Unset, a new store would count in summary_time_zone (#3280).
                    summary_time_zone=summary_settings["time_zone"],
                    summary_input_stamps=summary_settings["input_stamps"],
                    summary_coverage_line=summary_settings["coverage_line"],
                    embeddings_enabled=compacted, embedding_provider="voyage", embedding_model="voyage-4-lite",
                ) as engine:
                    if compacted:
                        warmup = _embedding_warmup_text(engine)
                        if "status: ready" not in warmup.splitlines():
                            raise RuntimeError(warmup)
                    rows, roles, summaries = _build(engine, fixture, level, clock, host_call)
                    builds.append(dict(store=fixture["store"], shape=fixture["shape"], level=level,
                                       roles=roles, summaries=summaries))
                    cells.extend(_arms(engine, fixture, level, rows, summaries, rollups_off, patch))
    result = pass_rule(cells)
    return dict(result, seed=seed, summary_settings=summary_settings, builds=builds, cells=cells,
                replay={shape: _replay_result(cells, shape) for shape in ("timed", "untimed")},
                recent_replay={shape: _recent_replay(cells, shape) for shape in ("timed", "untimed")})


def _counts(cells):
    counts = Counter()
    for cell in cells:
        arm = _local_arm(cell)
        counts[cell["arms"]["U"]["outcome"], arm, cell["arms"][arm]["outcome"]] += 1
    return ", ".join(f"U {u} → {arm} {'PENDING' if local == 'NOT_BUILT' else local}: {count}"
                     for (u, arm, local), count in sorted(counts.items()))


def _level_counts(report, level):
    cells = [cell for cell in report["cells"] if cell["level"] == level and not cell["shape"]]
    return {tool: _counts(cell for cell in cells if cell["tool"] == tool) for tool in TOOLS}


def _verdict_lines(report):
    yield report["verdict"]
    yield report["summary_level"]
    for item in report["summary_untested"]:
        yield f"{item['tool']} summaries UNTESTED under {item['arm']}"
    if report["pending"] and report["verdict"] == "FAIL":
        yield RECENT_PENDING


def _tool_label(cell):
    tool = cell["tool"]
    if cell["rollups"] is not None:
        tool += " (on)" if cell["rollups"] else " (off)"
    return tool


def _markdown(report):
    verdict, *details = _verdict_lines(report)
    lines = ["# Track S day-boundary cell", "", f"**{verdict}**", "", *details, ""]
    settings = report["summary_settings"]
    lines += [
        f"Summary settings · time_zone={settings['time_zone']}, "
        f"input_stamps={str(settings['input_stamps']).lower()}, "
        f"coverage_line={str(settings['coverage_line']).lower()}",
        "",
    ]
    for tool in TOOLS:
        groups = {
            (cell["store"], cell["shape"], cell["level"], cell["rollups"]): cell
            for cell in report["cells"] if cell["tool"] == tool
        }
        limit = next(iter(groups.values()))["reference_limit"]
        truncated = sum(cell["reference_truncated"] for cell in groups.values())
        lines.append(f"- {tool}: reference limit {limit}, {truncated} groups truncated")
    lines.append("")
    for flag in REFERENCE_GAPS:
        lines += [f"**{flag}**", ""]
        if not report[flag]:
            lines.append("- None")
        for cell in report[flag]:
            store = " ".join(filter(None, (cell["store"], cell["shape"])))
            lines.append(f"- {store} {cell['day']} {_tool_label(cell)} {cell['arm']}")
        lines.append("")
    lines += ["Replay raw lcm_recent uses event time to place rows in the asked day.", ""]
    for shape, result in report["replay"].items():
        issue = " (issue #1978)" if shape == "untimed" else ""
        lines.append(f"- Replay {shape}: **{result['verdict']}**{issue}")
        lines.append(f"- Replay {shape}, lcm_recent with local days (reported, not scored): {report['recent_replay'][shape]}")
    for level, title, score_key in (("raw", "Raw rows", "raw"), ("compacted", "Compacted summaries", "summaries")):
        cells = [cell for cell in report["cells"] if cell["level"] == level]
        content = sum(sum(role["rows"] for role in build["roles"].values())
                      if level == "raw" else len(build["summaries"])
                      for build in report["builds"] if build["level"] == level)
        lines += ["", f"## {title}", "", f"{content} stored items across {len(cells)} cells, including replay.", ""]
        lines.extend(f"- {tool}: {counts}" for tool, counts in _level_counts(report, level).items())
        headings = ["Store", "Day", "Tool", "Arm", "Outcome"]
        if level == "compacted":
            headings.extend(["Raw outcome", "Summary outcome"])
        headings.extend(["Gold", "Missing", "Extra", "Carried"])
        lines += ["", "| " + " | ".join(headings) + " |", "| " + " | ".join(["---"] * len(headings)) + " |"]
        for cell in cells:
            store = " ".join(filter(None, (cell["store"], cell["shape"])))
            for arm, result in cell["arms"].items():
                score = result.get(score_key, {})
                columns = [store, cell["day"], _tool_label(cell), arm, result["outcome"]]
                if level == "compacted":
                    columns.extend(result.get(part, {}).get("outcome", "—") for part in ("raw", "summaries"))
                columns.extend(" ".join(map(str, score.get(field, []))) or "—"
                               for field in ("gold", "missing", "extra", "carried"))
                lines.append("| " + " | ".join(columns) + " |")
    if report["failures"]:
        lines += ["", "## Failures", ""]
        for failure in report["failures"]:
            lines.append(f"- {failure['store']} {failure['day']} {failure['level']} {failure['tool']}, "
                         f"rule {failure['rule']}: U {failure['U']}, {failure['local_arm']} {failure['local']}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    if args.out.resolve() == Path.cwd().resolve():
        parser.error("--out must name an output directory other than the current working directory")
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="stores-", dir=args.out) as temp:
        report = _offline_report(Path(temp), args.seed)
    (args.out / "boundary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.out / "boundary.md").write_text(_markdown(report), encoding="utf-8")
    print(*_verdict_lines(report), sep="\n")
    for level in LEVELS:
        for tool, counts in _level_counts(report, level).items():
            print(f"{level} {tool}: {counts}")
    for shape, replay in report["replay"].items():
        print(f"Replay {shape}: {replay['verdict']}")
    for shape, outcomes in report["recent_replay"].items():
        print(f"Replay {shape} lcm_recent S: {outcomes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
