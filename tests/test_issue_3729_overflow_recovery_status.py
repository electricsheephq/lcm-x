"""Regression tests for #3729: surface failed overflow recovery in status and doctor."""

from __future__ import annotations

import ast
import importlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from hermes_lcm import command, tools as lcm_tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from tests.test_command_status import status_engine

# Hermes 1.0.8 and later has a setting of its own that the doctor also reports on.
pytestmark = pytest.mark.usefixtures("no_native_compaction_setting")


def _patch_char_tokens(monkeypatch):
    lcm_engine_module = importlib.import_module("hermes_lcm.engine")
    monkeypatch.setattr(
        lcm_engine_module,
        "count_message_tokens",
        lambda msg: len(msg.get("content", "")),
    )
    monkeypatch.setattr(
        lcm_engine_module,
        "count_messages_tokens",
        lambda messages: sum(len(msg.get("content", "")) for msg in messages),
    )
    monkeypatch.setattr(lcm_engine_module, "count_tokens", lambda text: len(text))
    monkeypatch.setattr(
        lcm_engine_module,
        "summarize_with_escalation",
        lambda **kwargs: ("summary", 1),
    )
    return lcm_engine_module


def _build_guardrail_engine(tmp_path: Path, monkeypatch) -> LCMEngine:
    _patch_char_tokens(monkeypatch)
    monkeypatch.setattr(command, "sqlite_wal_reset_affected", lambda: False)
    monkeypatch.setattr(lcm_tools, "sqlite_wal_reset_affected", lambda: False)
    db_bootstrap_module = importlib.import_module("hermes_lcm.db_bootstrap")
    monkeypatch.setattr(db_bootstrap_module, "sqlite_wal_reset_affected", lambda: False)
    config = LCMConfig(
        fresh_tail_count=2,
        leaf_chunk_tokens=100,
        database_path=str(tmp_path / "lcm_3729.db"),
        max_assembly_tokens=70,
        embeddings_enabled=False,
    )
    instance = LCMEngine(config=config)
    instance._session_id = "guardrail-session"
    instance.compression_count = 1
    return instance


def test_overflow_recovery_failure_surfaces_in_status_and_doctor(tmp_path: Path, monkeypatch) -> None:
    instance = _build_guardrail_engine(tmp_path, monkeypatch)

    initial_status = json.loads(lcm_tools.lcm_status({}, engine=instance))
    assert initial_status["overflow_recovery_failed"] is False
    assert initial_status["overflow_recovery_failed_at"] is None
    initial_doctor = json.loads(lcm_tools.lcm_doctor({}, engine=instance))
    assert initial_doctor["overall"] == "healthy"
    assert all(ch["check"] != "overflow_recovery" for ch in initial_doctor["checks"])
    initial_slash_doctor = command.handle_lcm_command("doctor", instance)
    assert "status: ok" in initial_slash_doctor.splitlines()
    assert "overflow_recovery:" not in initial_slash_doctor

    failed_messages = [
        {"role": "system", "content": "s" * 10},
        {"role": "assistant", "content": "a" * 20},
        {"role": "user", "content": "b" * 80},
    ]
    instance.compress(failed_messages, current_tokens=110)

    raw_status = instance.get_status()
    assert raw_status["overflow_recovery_failed"] is True
    failed_ts = raw_status["overflow_recovery_failed_at"]
    assert isinstance(failed_ts, float) and failed_ts > 0
    expected_iso = datetime.fromtimestamp(failed_ts, tz=timezone.utc).isoformat(timespec="seconds")

    tool_status = json.loads(lcm_tools.lcm_status({}, engine=instance))
    assert tool_status["overflow_recovery_failed"] is True
    assert tool_status["overflow_recovery_failed_at"] == expected_iso

    slash_status = command.handle_lcm_command("status", instance)
    assert "overflow_recovery_failed: yes" in slash_status.splitlines()
    assert f"overflow_recovery_failed_at: {expected_iso}" in slash_status.splitlines()

    tool_doctor = json.loads(lcm_tools.lcm_doctor({}, engine=instance))
    assert tool_doctor["overall"] == "warnings"
    overflow_check = next(ch for ch in tool_doctor["checks"] if ch["check"] == "overflow_recovery")
    assert overflow_check["status"] == "warn"
    assert overflow_check["detail"] == {
        "overflow_recovery_failed": True,
        "overflow_recovery_failed_at": expected_iso,
    }
    guidance = next(item for item in tool_doctor["guidance"] if item["check"] == "overflow_recovery")
    assert guidance["status"] == "warn"
    assert guidance["warning_only"] is True
    assert "LCM_MAX_ASSEMBLY_TOKENS" in guidance["operator_action"]

    slash_doctor = command.handle_lcm_command("doctor", instance)
    assert "status: action-recommended" in slash_doctor.splitlines()
    assert f"overflow_recovery: warn — At {expected_iso} the prompt was too large" in slash_doctor
    assert slash_doctor.count("overflow_recovery:") == 1
    assert slash_doctor.count(guidance["operator_action"]) == 1

    # A subsequent compression that fits clears the active failure flag and doctor warning,
    # while keeping the timestamp of the last failed recovery until session reset.
    success_messages = [
        {"role": "system", "content": "s" * 10},
        {"role": "user", "content": "a" * 20},
        {"role": "assistant", "content": "b" * 20},
        {"role": "user", "content": "c" * 20},
        {"role": "assistant", "content": "d" * 20},
    ]
    instance.compress(success_messages, current_tokens=90)

    recovered_tool_status = json.loads(lcm_tools.lcm_status({}, engine=instance))
    assert recovered_tool_status["overflow_recovery_failed"] is False
    assert recovered_tool_status["overflow_recovery_failed_at"] == expected_iso

    recovered_slash_status = command.handle_lcm_command("status", instance)
    assert "overflow_recovery_failed: no" in recovered_slash_status.splitlines()
    assert f"overflow_recovery_failed_at: {expected_iso}" in recovered_slash_status.splitlines()

    recovered_tool_doctor = json.loads(lcm_tools.lcm_doctor({}, engine=instance))
    assert recovered_tool_doctor["overall"] == "healthy"
    assert all(ch["check"] != "overflow_recovery" for ch in recovered_tool_doctor["checks"])
    recovered_slash_doctor = command.handle_lcm_command("doctor", instance)
    assert "status: ok" in recovered_slash_doctor.splitlines()
    assert "overflow_recovery:" not in recovered_slash_doctor

    instance._reset_session_counters()
    reset_tool_status = json.loads(lcm_tools.lcm_status({}, engine=instance))
    assert reset_tool_status["overflow_recovery_failed"] is False
    assert reset_tool_status["overflow_recovery_failed_at"] is None
    reset_slash_status = command.handle_lcm_command("status", instance)
    assert "overflow_recovery_failed" not in reset_slash_status


def test_status_remains_byte_identical_when_clean_and_handles_missing_timestamp(
    tmp_path: Path, monkeypatch
) -> None:
    stable = status_engine(tmp_path, "bound", monkeypatch)
    expected = json.loads((Path(__file__).parent / "fixtures" / "command_status.json").read_text())["bound"]
    text = command.handle_lcm_command("status", stable)
    assert text.replace(str(tmp_path / "status.db"), "<tmp>/status.db") == expected

    stable.get_status()["overflow_recovery_failed"] = True
    text = command.handle_lcm_command("status", stable)
    assert "overflow_recovery_failed: yes" in text.splitlines()
    assert "overflow_recovery_failed_at: (unknown)" in text.splitlines()


def test_doctor_handles_failed_flag_without_timestamp(tmp_path: Path, monkeypatch) -> None:
    instance = _build_guardrail_engine(tmp_path, monkeypatch)
    instance._last_overflow_recovery_failed = True
    instance._last_overflow_recovery_failed_at = None

    tool_doctor = json.loads(lcm_tools.lcm_doctor({}, engine=instance))
    overflow_check = next(ch for ch in tool_doctor["checks"] if ch["check"] == "overflow_recovery")
    assert overflow_check["detail"] == {
        "overflow_recovery_failed": True,
        "overflow_recovery_failed_at": None,
    }
    slash_doctor = command.handle_lcm_command("doctor", instance)
    assert "overflow_recovery: warn — At (unknown)" in slash_doctor


def _direct_overflow_recovery_failed_assignments(path: Path) -> list[tuple[str, int]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    findings: list[tuple[str, int]] = []

    def _is_target(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
            and node.attr == "_last_overflow_recovery_failed"
        )

    def _iter_targets(target: ast.AST):
        if isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                yield from _iter_targets(elt)
        else:
            yield target

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.scopes: list[str] = []

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.scopes.append(node.name)
            self.generic_visit(node)
            self.scopes.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self.scopes.append(node.name)
            self.generic_visit(node)
            self.scopes.pop()

        def visit_Assign(self, node: ast.Assign) -> None:
            for target in node.targets:
                for subtarget in _iter_targets(target):
                    if _is_target(subtarget):
                        scope = self.scopes[-1] if self.scopes else "<module>"
                        findings.append((scope, node.lineno))
            self.generic_visit(node)

        def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
            if node.value is not None and _is_target(node.target):
                scope = self.scopes[-1] if self.scopes else "<module>"
                findings.append((scope, node.lineno))
            self.generic_visit(node)

    _Visitor().visit(tree)
    return findings


def test_overflow_recovery_failed_assignments_use_setter() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    compaction_assignments = _direct_overflow_recovery_failed_assignments(repo_root / "compaction.py")
    assert compaction_assignments == [], (
        f"compaction.py must route _last_overflow_recovery_failed writes through "
        f"_set_overflow_recovery_failed(): {compaction_assignments}"
    )

    engine_assignments = _direct_overflow_recovery_failed_assignments(repo_root / "engine.py")
    allowed = {"__init__", "_set_overflow_recovery_failed"}
    disallowed = [(scope, lineno) for scope, lineno in engine_assignments if scope not in allowed]
    assert disallowed == [], (
        f"engine.py must route _last_overflow_recovery_failed writes outside __init__ through "
        f"_set_overflow_recovery_failed(): {disallowed}"
    )
    assert any(scope == "_set_overflow_recovery_failed" for scope, _ in engine_assignments)


def test_recovery_floor_shortfall_records_timestamp_in_status_and_doctor(
    tmp_path: Path, monkeypatch
) -> None:
    instance = _build_guardrail_engine(tmp_path, monkeypatch)
    instance._recovery_floor_shortfall = True
    # Content fits well within assembly_cap_override=70, so only _recovery_floor_shortfall fails.
    instance._finalize_forced_overflow_result(
        original_messages=[],
        compressed=[{"role": "user", "content": "ok"}],
        assembly_cap_override=70,
    )

    raw_status = instance.get_status()
    assert raw_status["overflow_recovery_failed"] is True
    failed_ts = raw_status["overflow_recovery_failed_at"]
    assert isinstance(failed_ts, float) and failed_ts > 0
    expected_iso = datetime.fromtimestamp(failed_ts, tz=timezone.utc).isoformat(timespec="seconds")

    tool_status = json.loads(lcm_tools.lcm_status({}, engine=instance))
    assert tool_status["overflow_recovery_failed"] is True
    assert tool_status["overflow_recovery_failed_at"] == expected_iso

    slash_status = command.handle_lcm_command("status", instance)
    assert "overflow_recovery_failed: yes" in slash_status.splitlines()
    assert f"overflow_recovery_failed_at: {expected_iso}" in slash_status.splitlines()

    tool_doctor = json.loads(lcm_tools.lcm_doctor({}, engine=instance))
    overflow_check = next(ch for ch in tool_doctor["checks"] if ch["check"] == "overflow_recovery")
    assert overflow_check["detail"] == {
        "overflow_recovery_failed": True,
        "overflow_recovery_failed_at": expected_iso,
    }
    slash_doctor = command.handle_lcm_command("doctor", instance)
    assert f"overflow_recovery: warn — At {expected_iso} the prompt was too large" in slash_doctor

    # Clearing via the setter (as on_session_start does) clears the active flag and warning
    # while keeping overflow_recovery_failed_at until session reset.
    instance._set_overflow_recovery_failed(False)
    cleared_status = json.loads(lcm_tools.lcm_status({}, engine=instance))
    assert cleared_status["overflow_recovery_failed"] is False
    assert cleared_status["overflow_recovery_failed_at"] == expected_iso
    cleared_slash_status = command.handle_lcm_command("status", instance)
    assert "overflow_recovery_failed: no" in cleared_slash_status.splitlines()
    assert f"overflow_recovery_failed_at: {expected_iso}" in cleared_slash_status.splitlines()
    cleared_doctor = json.loads(lcm_tools.lcm_doctor({}, engine=instance))
    assert all(ch["check"] != "overflow_recovery" for ch in cleared_doctor["checks"])


def test_fits_again_without_a_summary(tmp_path, monkeypatch):
    instance = _build_guardrail_engine(tmp_path, monkeypatch)
    messages = [
        {"role": "system", "content": "s" * 10},
        {"role": "assistant", "content": "a" * 20},
        {"role": "user", "content": "b" * 80},
    ]
    instance.compress(messages, current_tokens=110)
    failed = instance.get_status()
    assert failed["overflow_recovery_failed"]
    assert failed["overflow_recovery_failed_at"] is not None
    instance.threshold_tokens = 70
    instance._maybe_engage_fresh_tail_pressure_yield(messages[:-1], observed_tokens=30)
    status = instance.get_status()
    assert not status["overflow_recovery_failed"]
    assert status["overflow_recovery_failed_at"] == failed["overflow_recovery_failed_at"]
    assert status["total_compactions"] == failed["total_compactions"]
    assert "overflow_recovery:" not in command.handle_lcm_command("doctor", instance)
    doctor = json.loads(lcm_tools.lcm_doctor({}, engine=instance))
    assert all(check["check"] != "overflow_recovery" for check in doctor["checks"])


def test_ordinary_noop_clears_warning(tmp_path, monkeypatch):
    instance = _build_guardrail_engine(tmp_path, monkeypatch)
    instance._set_overflow_recovery_failed(True)
    when = instance._last_overflow_recovery_failed_at
    instance.compress([{"role": "user", "content": "hi"}], current_tokens=2)
    assert instance._last_compression_status == "noop"
    assert not instance._last_overflow_recovery_failed
    assert instance._last_overflow_recovery_failed_at == when


def test_ordinary_error_keeps_warning(tmp_path, monkeypatch):
    instance = _build_guardrail_engine(tmp_path, monkeypatch)
    instance._set_overflow_recovery_failed(True)
    when = instance._last_overflow_recovery_failed_at

    def fail(messages, **kwargs):
        instance._last_compression_status = "error"
        return messages

    monkeypatch.setattr(instance, "_compress_impl", fail)
    instance.compress([{"role": "user", "content": "hi"}], current_tokens=2)
    assert instance._last_compression_status == "error"
    assert instance._last_overflow_recovery_failed
    assert instance._last_overflow_recovery_failed_at == when


@pytest.mark.parametrize("status, clears", [("compacted", True), ("noop", False)])
def test_a_retry_after_a_refused_prompt_clears_the_warning_only_when_it_wrote_a_summary(tmp_path, monkeypatch, status, clears):
    instance = _build_guardrail_engine(tmp_path, monkeypatch)
    instance._set_overflow_recovery_failed(True)
    when = instance._last_overflow_recovery_failed_at

    def finish(messages, **kwargs):
        instance._last_compression_status = status
        return messages

    monkeypatch.setattr(instance, "_compress_impl", finish)
    instance.compress([{"role": "user", "content": "hi"}], current_tokens=2, bypass_cooldown=True)
    assert instance._last_overflow_recovery_failed is not clears
    assert instance._last_overflow_recovery_failed_at == when


@pytest.mark.parametrize("prompt_tokens, warns", [(1, False), (0, True), (10**9, True)])
def test_the_providers_count_below_the_threshold_clears_the_warning(tmp_path, monkeypatch, prompt_tokens, warns):
    instance = _build_guardrail_engine(tmp_path, monkeypatch)
    instance._set_overflow_recovery_failed(True)
    when = instance._last_overflow_recovery_failed_at
    instance.threshold_tokens = 100
    instance.update_from_response({"prompt_tokens": prompt_tokens})
    assert instance._last_overflow_recovery_failed is warns
    assert instance._last_overflow_recovery_failed_at == when
