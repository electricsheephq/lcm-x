import json
import os
import socket
import subprocess
import sys
from contextlib import closing
from hashlib import sha256

import pytest

from bench.instruments.history_card import run


@pytest.fixture
def cells(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for key in list(os.environ):
        if key != "HERMES_HOME" and key.startswith(("LCM_", "HERMES_")):
            monkeypatch.delenv(key)
    # Register the original socket functions so pytest restores them after the test.
    for name in ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr", "getnameinfo",
                 "create_connection"):
        monkeypatch.setattr(socket, name, getattr(socket, name))
    for name in ("connect", "connect_ex", "sendto"):
        monkeypatch.setattr(socket.socket, name, getattr(socket.socket, name))
    run.rt.deny_network()
    return run.load_cells()


def test_cli_arms_match_all_off(tmp_path, monkeypatch):
    for key in run.ARMS["all-off"]:
        monkeypatch.setenv(key, "true")
    monkeypatch.setenv("LCM_TEMPORAL_ROLLUPS_ENABLED", "false")
    expected_settings = {
        "default": {},
        "all-off": {"LCM_RECALL_EXACT_RERUN_ENABLED": "false", "LCM_ROLLUP_PAGED_READ_ENABLED": "false"},
        "s2-on": {"LCM_RECALL_EXACT_RERUN_ENABLED": "true", "LCM_ROLLUP_PAGED_READ_ENABLED": "false"},
        "s3-on": {"LCM_RECALL_EXACT_RERUN_ENABLED": "false", "LCM_ROLLUP_PAGED_READ_ENABLED": "true"},
    }
    answers = {}
    for arm, settings in expected_settings.items():
        out = tmp_path / arm
        subprocess.run([sys.executable, "-m", "bench.instruments.history_card.run", "--arm", arm,
                        "--out", str(out)], cwd=run.rt.REPO, check=True, timeout=120)
        card = json.loads((out / "card.json").read_text())
        rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
        assert len(rows) == 5
        assert card["settings"] == settings
        paged_read = arm in {"default", "s3-on"}
        assert card["effective_switches"] == {
            "recall_exact_rerun_enabled": arm == "s2-on",
            "rollup_paged_read_enabled": paged_read,
        }
        recall_counts = {"found": 2, "absent": 1} if arm == "s2-on" else {"absent": 3}
        rollup_counts = {"built": 2} if paged_read else {"failed": 1, "built": 1}
        assert card["counts"] == {"A": recall_counts, "B": rollup_counts}
        for checks in card["store_checks"].values():
            for check in checks:
                assert [check[name] for name in ("lost", "changed", "duplicated")] == [0, 0, 0]
        for row in rows:
            if row["cell"] == "A":
                assert row["elapsed_ms"] > 0
            else:
                assert set(row["elapsed_ms"]) == set(row["read_ms"]) == {"day", "week", "month"}
                assert all(0 < row["read_ms"][period] <= row["elapsed_ms"][period]
                           for period in row["elapsed_ms"])
        control = next(row["answer"] for row in rows if row.get("fixture") == "under-limit")
        assert control["outcome"] == control["week_outcome"] == control["month_outcome"] == "built"
        assert control["day_status"] == control["week"] == control["month"] == "ready"
        over_limit = next(row["answer"] for row in rows if row.get("fixture") == "over-limit")
        status = "ready" if paged_read else "failed"
        assert over_limit["day_status"] == over_limit["week"] == over_limit["month"] == status
        hashes = control["summary_sha256"]
        assert set(hashes) == {"day", "week", "month"}
        assert all(len(digest) == 64 for digest in hashes.values())
        answers[arm] = [{key: value for key, value in row.items() if key not in {"arm", "elapsed_ms", "read_ms"}}
                        for row in rows]
    assert answers["default"] == answers["s3-on"]
    assert [row for row in answers["s3-on"] if row.get("fixture") != "over-limit"] == [
        row for row in answers["all-off"] if row.get("fixture") != "over-limit"
    ]
    for before, after in zip(answers["all-off"], answers["s2-on"], strict=True):
        if before["kind"] in {"identifier", "quoted"}:
            assert after["status"] == "found"
            assert after["answer"]["fts_rerun"] is True
            assert after["answer"]["semantic_hit_returned"] is True
        else:
            assert after == before


def test_capped_recall_with_and_without_forced_rerun(cells, tmp_path, monkeypatch):
    monkeypatch.setenv("LCM_RECALL_EXACT_RERUN_ENABLED", "false")
    off, _ = cells.recall_cell(tmp_path / "off.db")
    monkeypatch.setenv("LCM_RECALL_EXACT_RERUN_ENABLED", "true")
    on, _ = cells.recall_cell(tmp_path / "on.db")
    assert {row["kind"]: row["status"] for row in off} == {
        "identifier": "absent", "quoted": "absent", "plain": "absent",
    }
    assert {row["kind"]: row["status"] for row in on} == {
        "identifier": "found", "quoted": "found", "plain": "absent",
    }
    for before, after in zip(off, on, strict=True):
        for row in (before, after):
            answer = row["answer"]
            diagnostic = (
                f"kind={row['kind']!r}, degraded_reason={answer['degraded_reason']!r}, "
                f"elapsed_ms={row['elapsed_ms']}"
            )
            assert answer["first_fts_capped_expiry"], diagnostic
            assert answer["semantic_hit_returned"], diagnostic
        assert before["answer"]["arms_called"] == ["fts", "summary", "chunk"]
        if after["kind"] in {"identifier", "quoted"}:
            assert after["answer"]["arms_called"] == ["fts", "summary", "chunk", "fts"]
        else:
            assert after["answer"]["arms_called"] == ["fts", "summary", "chunk"]


def test_recall_records_query_routes(cells, tmp_path):
    rows, _ = cells.recall_cell(tmp_path / "routes.db")
    answers = {row["kind"]: row["answer"] for row in rows}
    assert answers["identifier"]["identifier_route"] is True
    assert answers["quoted"]["quoted_phrases"] == ["cobalt harbor"]


@pytest.mark.parametrize("structured", [None, ["provider unavailable; retry later", "budget reached"]])
def test_recall_preserves_degraded_reasons(cells, tmp_path, monkeypatch, structured):
    reason = "provider unavailable; retry later; budget reached"
    payload = {"hits": [], "degraded_reason": reason}
    if structured is not None:
        payload["degraded_reasons"] = structured
    monkeypatch.setattr(cells.tools, "lcm_recall", lambda *_args, **_kwargs: json.dumps(payload))
    rows, _ = cells.recall_cell(tmp_path / "degraded.db")
    for row in rows:
        assert row["answer"]["degraded_reason"] == reason
        if structured is None:
            assert "degraded_reasons" not in row["answer"]
        else:
            assert row["answer"]["degraded_reasons"] == structured


def test_rollup_at_original_and_raised_limit(cells, tmp_path, monkeypatch):
    monkeypatch.setenv("LCM_ROLLUP_PAGED_READ_ENABLED", "false")
    rows, _ = cells.rollup_cell(tmp_path / "baseline.db")
    failed = rows[0]["answer"]
    assert failed["day_status"] == "failed"
    assert failed["error"] == "RollupWorkLimitExceeded: scope frontier exceeds bounded work limit (4096)"
    assert failed["failure_log_level"] == "WARNING"
    with monkeypatch.context() as raised:
        raised.setattr(cells.rollup_builder, "_FRONTIER_WORK_LIMIT", cells.OLD_SUMMARIES + 2)
        rows, _ = cells.rollup_cell(tmp_path / "raised.db")
    built = rows[0]["answer"]
    assert built["outcome"] == "built"
    assert built["day_status"] == built["week"] == built["month"] == "ready"
    monkeypatch.setenv("LCM_ROLLUP_PAGED_READ_ENABLED", "true")
    paged, _ = cells.rollup_cell(tmp_path / "paged.db")
    assert paged[0]["answer"]["source_node_ids"] == built["source_node_ids"]


def test_under_limit_rollup_records_source_nodes(cells, tmp_path):
    rows, _ = cells.rollup_cell(tmp_path / "under.db", old_summaries=cells.UNDER_LIMIT_OLD_SUMMARIES)
    answer = rows[0]["answer"]
    sources = answer["source_node_ids"]
    assert sources["day"] == sorted(sources["day"])
    # Exactly the new day's two leaves: none of the old July summaries feed August.
    assert len(sources["day"]) == 2 and min(sources["day"]) > cells.UNDER_LIMIT_OLD_SUMMARIES
    # August has only one day with summaries, so all three periods use the same nodes.
    assert sources["day"] == sources["week"] == sources["month"]
    digest = sha256(json.dumps(sources["day"], separators=(",", ":")).encode("utf-8")).hexdigest()
    assert answer["source_node_ids_sha256"] == dict.fromkeys(("day", "week", "month"), digest)


def test_store_check_detects_deleted_row(cells, tmp_path):
    db = tmp_path / "loss.db"
    with closing(cells.MessageStore(db)) as store:
        row = cells._append(store, "fixture", "A planted message", cells._timestamp(cells.DAY))
        with cells.store_check(db) as counts:
            store._conn.execute("DELETE FROM messages WHERE store_id = ?", (row,))
            store._conn.commit()
    assert [counts[name] for name in ("lost", "changed", "duplicated")] == [1, 0, 0]
