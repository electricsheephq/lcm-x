"""Memory-only facts and rendering for /lcm map."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any

from . import tokens


_PROMPT_FIELDS = ("context_length", "threshold_tokens", "last_prompt_tokens")
_MESSAGE_COUNTS = (
    "tokens_before", "tokens_after", "summary_prefix_tokens_before",
    "summary_prefix_tokens_after", "summary_prefix_target_tokens",
)
_DEPTH_FIELDS = ("depth_target_tokens", "fixed_load_tokens", "whole_prompt_tokens_after")
_NOT_MEASURED = "not measured"


@dataclass(frozen=True)
class MapFacts:
    prompt: dict[str, int | None]
    compression_count: int | None
    last_compaction: dict[str, Any] | None
    token_counter: dict[str, str | None]


def _count(value: Any) -> int | None:
    return value if type(value) is int and 0 <= value < 2**63 else None


def _measure(value: Any) -> int | float | None:
    if type(value) is int:
        return _count(value)
    return value if type(value) is float and 0 <= value < float("inf") else None


def _code(value: Any) -> str | None:
    # A no-op can record prose with store metadata in stop_reason. Display codes only.
    return value if isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_]*", value) else None


def _difference(left: int | None, right: int | None) -> int | None:
    return left - right if left is not None and right is not None else None


def _provider_prompt(engine: Any, sweep: dict) -> int | float | str | None:
    if "provider_prompt_tokens_next_request" not in sweep:
        return "unavailable"
    value = sweep.get("provider_prompt_tokens_next_request")
    if value is not None:
        return _measure(value)
    pending = getattr(engine, "_pending_after_pass_prompt", None)
    return "pending" if isinstance(pending, tuple) and pending and pending[0] is sweep else "unavailable"


def _collect_compaction(engine: Any) -> dict[str, Any] | None:
    sweep = getattr(engine, "_last_threshold_full_sweep", {})
    if isinstance(sweep, dict) and (not sweep or sweep.get("status") == "never_run"):
        return None
    if not isinstance(sweep, dict):
        sweep = {}
    record = {
        key: _count(sweep.get(key))
        for key in ("total_passes", "leaf_passes", "condensation_passes", *_MESSAGE_COUNTS)
    }
    duration = _measure(sweep.get("duration_ms"))
    budget = sweep.get("budget_exhausted")
    raw_reason = sweep.get("stop_reason")
    # compaction.py's finished sweep record alone carries post_drain_condensation_skipped; it counts its own output
    # (before the final fit) and re-reads the summary prefix with LCM-X's counter. Both stub-first exits count their
    # returned list, but only one re-reads the prefix. Running, no-op and early-error records carry the start figures
    # forward (Hermes' own count when Hermes gave one), so the map says "not measured" for what a record did not count.
    finished = "post_drain_condensation_skipped" in sweep
    measured = finished or raw_reason == "stub_first_exit"
    record.update(
        status=_code(sweep.get("status")),
        stop_reason=_code(raw_reason),
        stop_reason_hidden=bool(isinstance(raw_reason, str) and raw_reason and _code(raw_reason) is None),
        duration_ms=duration,
        duration_seconds=round(duration / 1000, 1) if duration is not None else None,
        budget_exhausted=budget if type(budget) is bool else None,
    )
    if not measured:
        record["tokens_after"] = _NOT_MEASURED
    if not finished:
        record["summary_prefix_tokens_after"] = _NOT_MEASURED
    met = sweep.get("depth_target_met")
    optional_fields = (*_DEPTH_FIELDS, "depth_target_met", "depth_token_scale", "provider_prompt_tokens_next_request")
    if any(key in sweep for key in optional_fields):
        record.update({key: _count(sweep.get(key)) for key in _DEPTH_FIELDS})
        record.update(
            # A record still marked running never reached its stop, so its flag says nothing yet.
            depth_target_met=met if type(met) is bool and record.get("status") != "running" else None,
            depth_token_scale=_measure(sweep.get("depth_token_scale")),
            provider_prompt_tokens_next_request=_provider_prompt(engine, sweep),
        )
    return record


def collect_map(engine: Any) -> MapFacts:
    """Snapshot the diagnostic fields needed by either renderer."""
    prompt = {field: _count(getattr(engine, field, None)) for field in _PROMPT_FIELDS}
    threshold = prompt.get("threshold_tokens")
    # A cleared context length sets the trigger to 0; there is no headroom to report then.
    prompt.update(headroom_to_trigger=_difference(threshold, prompt.get("last_prompt_tokens")) if threshold else None)
    counter = tokens.token_counter_status()
    if not isinstance(counter, dict):
        counter = {}
    encoding = counter.get("encoding")
    return MapFacts(
        prompt=prompt,
        compression_count=_count(getattr(engine, "compression_count", None)),
        last_compaction=_collect_compaction(engine),
        token_counter={
            "counter": _code(counter.get("counter")),
            "encoding": "" if encoding == "" else _code(encoding),
            "state": _code(counter.get("state")),
        },
    )


def _row(id_: str, warning: bool | None, number: int | float | None, detail: str, unit: str = "") -> dict:
    status = "n/a" if warning is None else "warn" if warning else "pass"
    return dict(id=id_, status=status, number=number, detail=detail, unit=unit)


def _scorecard(facts: MapFacts) -> list[dict]:
    sweep = facts.last_compaction or {}
    target = sweep.get("depth_target_tokens")
    met = sweep.get("depth_target_met")
    reason = sweep.get("stop_reason")
    provider = _measure(sweep.get("provider_prompt_tokens_next_request"))
    prefix_target = sweep.get("summary_prefix_target_tokens")
    prefix_after = _measure(sweep.get("summary_prefix_tokens_after"))
    headroom = facts.prompt.get("headroom_to_trigger") if facts.prompt.get("last_prompt_tokens") else None
    counter = facts.token_counter.get("counter")
    fixed_load = sweep.get("fixed_load_tokens")
    mixed_load = fixed_load + prefix_target if fixed_load is not None and prefix_target is not None else None
    has_depth_flag = bool(target) and met is not None
    char_estimate = counter == "char_estimate"
    return [
        _row("depth_target_unreached", not met if has_depth_flag else None,
             target if has_depth_flag else None,
             f"Depth target met at stop: {'unknown' if met is None else 'yes' if met else 'no'}; "
             f"stop reason: {reason or 'unknown'}.", "host"),
        _row("real_prompt_above_depth_target", provider > target if target and provider is not None else None,
             provider, "Next real host prompt compared with the depth target.", "host"),
        # Condensation reports summary_prefix_target_reached even when the prefix was already under its target, and a
        # budget stop can leave it above, so the row compares the recorded prefix after the sweep with the target.
        _row("summary_prefix_at_cap",
             prefix_after >= prefix_target if prefix_target and prefix_after is not None else None, prefix_after,
             f"Summary prefix after the last sweep: {_display(sweep.get('summary_prefix_tokens_after'))}; "
             f"at its start: {_display(sweep.get('summary_prefix_tokens_before'))}; target: {_display(prefix_target)}. "
             "Warns when the prefix is at or above its target after the sweep.", counter or "unknown"),
        _row("headroom_to_trigger", headroom <= 0 if headroom is not None else None,
             headroom, "Trigger minus the last real host prompt.", "host"),
        _row("depth_target_reachable", mixed_load >= target if target and mixed_load is not None else None,
             mixed_load, "Prefix target plus peak host remainder (mixed units).", f"{counter or 'unknown'} + host"),
        _row("token_counter", char_estimate if counter else None, None,
             "Figures are a character-count estimate: about 4 characters per token for plain text, fewer for long "
             "hex strings and for text that is at least a fifth non-ASCII." if char_estimate
             else f"Counter: {counter or 'unknown'}."),
    ]


def _known(value: Any) -> Any:
    return "unknown" if value is None else value


def _display(value: Any, unit: str = "") -> str:
    if type(value) in (int, float):
        return f"{value:,} {unit}".rstrip()
    return str(_known(value))


_SWEEP_SCOPE = "the last threshold sweep this engine recorded; it may be from an earlier session on this engine"
_NO_SWEEP = "no threshold sweep recorded since start"


def _sweep_note(facts: MapFacts) -> str:
    # The record carries no session of its own, and a rebind keeps it, so the map states its scope every time.
    return _NO_SWEEP if facts.last_compaction is None else _SWEEP_SCOPE


def render_map(facts: MapFacts) -> str:
    """Render a prompt snapshot, the last threshold sweep and the health scorecard."""
    prompt = facts.prompt
    counter = facts.token_counter.get("counter") or "unknown"
    lines = ["Prompt"]
    for label, key in (
        ("Context length", "context_length"), ("Trigger", "threshold_tokens"),
        ("Last real prompt", "last_prompt_tokens"), ("Headroom to trigger", "headroom_to_trigger"),
    ):
        lines.append(f"{label}: {_display(prompt.get(key), 'host')}")
    lines.extend(["", "Last threshold sweep", f"Compactions in this session: {_display(facts.compression_count)}"])
    sweep = facts.last_compaction
    if sweep is None:
        lines.append(_NO_SWEEP)
    else:
        duration = sweep.get("duration_seconds")
        lines.append(f"Scope: {_SWEEP_SCOPE}")
        lines.extend([
            f"Status: {_known(sweep.get('status'))}",
            f"Stop reason: {'text not shown' if sweep.get('stop_reason_hidden') else _known(sweep.get('stop_reason'))}",
            f"Passes: {_display(sweep.get('total_passes'))} total, "
            f"{_display(sweep.get('leaf_passes'))} leaf, {_display(sweep.get('condensation_passes'))} condensation",
            f"Duration: {f'{duration:.1f} seconds' if duration is not None else 'unknown'}",
            f"Budget exhausted: {_known(sweep.get('budget_exhausted'))}",
            f"Prompt at start: {_display(sweep.get('tokens_before'))} (Hermes' count when it gave one, else {counter})",
            f"Sweep output (before the final fit): {_display(sweep.get('tokens_after'), counter)}",
            f"Summary prefix: {_display(sweep.get('summary_prefix_tokens_after'), counter)} "
            f"(before {_display(sweep.get('summary_prefix_tokens_before'), counter)}, "
            f"target {_display(sweep.get('summary_prefix_target_tokens'), counter)})",
        ])
        if "depth_target_tokens" in sweep:
            lines.extend([
                f"Depth target: {_display(sweep.get('depth_target_tokens'), 'host')}",
                f"Fixed load (peak host remainder): {_display(sweep.get('fixed_load_tokens'), 'host')}",
                f"Whole prompt after compaction (estimate): "
                f"{_display(sweep.get('whole_prompt_tokens_after'), f'{counter} + host')}",
                f"Next request real prompt: {_display(sweep.get('provider_prompt_tokens_next_request'), 'host')}",
                f"Depth scale: {_display(sweep.get('depth_token_scale'))}",
            ])
    encoding = _known(facts.token_counter.get("encoding")) or "none"
    state = _known(facts.token_counter.get("state"))
    lines.extend(["", f"Scorecard ({counter}, encoding {encoding}, state {state})"])
    for row in _scorecard(facts):
        number = _display(row.get("number"), row.get("unit"))
        lines.append(f"{row.get('id')}: {row.get('status')} ({number}). {row.get('detail')}")
    return "\n".join(lines)


def render_map_json(facts: MapFacts) -> str:
    """Render the same snapshot with stable keys for comparison."""
    sweep = facts.last_compaction
    counter = facts.token_counter.get("counter") or "unknown"
    compaction_units = dict.fromkeys(_MESSAGE_COUNTS, counter)
    compaction_units.update(tokens_before=f"host when given, else {counter}")
    if sweep is not None and "depth_target_tokens" in sweep:
        compaction_units.update(dict.fromkeys(
            ("depth_target_tokens", "fixed_load_tokens", "provider_prompt_tokens_next_request"), "host",
        ))
        compaction_units.update(whole_prompt_tokens_after=f"{counter} + host (estimate)")
    return json.dumps({
        "prompt": {key: _known(value) for key, value in facts.prompt.items()},
        "compression_count": _known(facts.compression_count),
        "last_threshold_sweep": {key: _known(value) for key, value in sweep.items()} if sweep is not None else None,
        "sweep_note": _sweep_note(facts),
        "token_counter": {key: _known(value) for key, value in facts.token_counter.items()},
        "scorecard": _scorecard(facts),
        "units": {"prompt": "host", "last_threshold_sweep": compaction_units if sweep is not None else {}},
    }, sort_keys=True)


def _map_text(engine: Any) -> str:
    return render_map(collect_map(engine))


def _map_json_text(engine: Any) -> str:
    return render_map_json(collect_map(engine))
