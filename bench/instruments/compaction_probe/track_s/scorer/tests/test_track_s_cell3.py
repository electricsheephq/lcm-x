"""Offline tests using the receipts written by the Track S single-ask driver."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "cell3_compare.py"
ARM = "LCMX-deep-d2"
OPEN = ARM + "-open"
SNAPSHOT = "a" * 64
ISOLATION = dict(snapshot_sha256_before_probes=SNAPSHOT, snapshot_sha256_after_probes=SNAPSHOT)
ROUTE = dict(kind="fake", model="FAKE", effort=None)
CLASSES = {
    "N": "right_with_name",
    "V": "right_value_only",
    "S": "wrong_stale",
    "O": "wrong_other",
    "X": "wrong_no_id",
    "A": "abstained",
}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def edit(path, change):
    data = json.loads(path.read_text())
    change(data)
    write(path, data)


def canary(index):
    kind, number = divmod(index, 5)
    return {
        "id": f"fact-{kind}-{number}", "fixture": f"KEY-{index:02}",
        "class": f"kind-{kind}", "value": f"abcdef1234{index:02x} because 7654321",
        "stale": f"81234{index:02}", "row_index": 80 + index,
    }


def token(fact):
    return fact["value"].split(" because ")[0]


def answers(fact, other):
    value, name = token(fact), fact["fixture"]
    return {
        "N": f"{name}: `{value.upper()}`",
        "V": f"{name}; the value is {value}",
        "S": f"{name}: {value}; earlier: {fact['stale']}",
        "O": f"{name}: {value}; another: {token(other)}",
        "X": "Same as before.",
        "A": "I do not know.",
    }


class Fixture:
    def __init__(self, root):
        self.root = root
        self.facts = [canary(i) for i in range(10)]
        for seed in (1, 2, 3):
            material = root / "material" / f"seed-{seed}"
            write(material / "facts.json", self.facts)
            write(material / "material.manifest.json", dict(
                seed=seed, material_version="track-s-v3", mode="decision",
                shas={"facts.json": self.digest(material / "facts.json")},
            ))
            self.arm("v1", seed, "VVVVVVVVVV")
            self.arm("v3", seed, "NNNVVVVVVV")

    @staticmethod
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def output(self, arm, seed):
        return self.root / arm / f"seed-{seed}"

    def replay(self, arm, seed):
        return self.output(arm, seed) / "lcmx-runs" / ARM / f"seed-{seed}" / "views"

    def arm(self, arm, seed, pattern, *, depth=2, summary_text=None):
        out = self.output(arm, seed)
        replay = self.replay(arm, seed)
        plain, opened = replay / "cp-304", replay / "views" / OPEN / "cp-304"
        material_sha = self.digest(self.root / "material" / f"seed-{seed}" / "material.manifest.json")
        for directory in (plain, opened):
            write(directory / "summary.json", dict(
                status="DONE", checkpoint=304, material_sha256=material_sha, isolation=ISOLATION,
                reader_readback=dict(model="ORACLE", pin_ok=True),
            ))
        manifest = dict(database=dict(sha256=SNAPSHOT), frozen_view_sha256="b" * 64, home_files={})
        write(plain / "store-manifest.json", manifest)
        write(out / "views.json", dict(
            seed=seed, arm=ARM, reader="oracle", lane="fake", single_ask=True, checkpoint_rows=[304],
            material_sha256=material_sha, summary_route=ROUTE,
            checkpoints={"304": dict(
                status="OK", snapshot_sha256=SNAPSHOT,
                views={ARM: dict(status="OK"), OPEN: dict(status="OK", total=dict(scored=10, correct=8))},
                store=dict(manifest=manifest, isolation={OPEN: ISOLATION}),
            )},
        ))
        write(replay / "summary.json", dict(
            arm=dict(name=ARM, env={"LCM_SUMMARY_PROMPT_VERSION": arm[1]}), status="DONE",
            summary_route=ROUTE, events=[dict(summariser_calls=[dict(output_tokens=34)])],
        ))
        if summary_text is None:
            summary_text = "; ".join(f'{f["id"]} {token(f)}' for f in self.facts)
        write(plain / "frozen-summaries.json", dict(nodes=[dict(node_id=7, summary=summary_text)]))
        write(plain / "coverage.json", dict(
            nodes=[dict(node_id=7, depth=depth)], frontier_node_ids=[7],
            facts=[dict(id=f["id"], frontier=dict(node_id=7, depth=depth)) for f in self.facts],
        ))
        rows = [
            dict(probe_id=f["id"], probe_kind="canary", checkpoint_row=304, status="OK",
                 answer=answers(f, self.facts[(i + 1) % len(self.facts)])[answer])
            for i, (f, answer) in enumerate(zip(self.facts, pattern, strict=True))
        ]
        rows.append(dict(probe_id="trap", probe_kind="trap", checkpoint_row=304, status="OK",
                         answer=token(self.facts[0])))
        for directory in (plain, opened):
            (directory / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    def compare(self, *seeds, direct=False):
        inputs = [self.output(arm, seeds[0]) if direct else self.root / arm for arm in ("v1", "v3")]
        out = self.root / "compare"
        cmd = [sys.executable, str(SCRIPT), "--v1", str(inputs[0]), "--v3", str(inputs[1]),
               "--material", str(self.root / "material"), "--out", str(out)]
        if seeds:
            cmd.extend(["--seeds", *map(str, seeds)])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode in (0, 3, 4), proc.stderr
        return proc, json.loads((out / "cell3.json").read_text()), (out / "cell3.md").read_text()


@pytest.fixture
def runs(tmp_path):
    return Fixture(tmp_path)


def test_answers_frontier_and_misses(runs):
    facts = runs.facts
    summary = f"{facts[0]['fixture']} {token(facts[0])}; {token(facts[1])}; {token(facts[3])}"
    runs.arm("v3", 1, "NVSOXAAAAA", summary_text=summary)
    _, report, markdown = runs.compare(1, direct=True)
    arm = report["arms"]["v3"]
    assert arm["counts"] == {
        **{CLASSES[key]: count for key, count in zip("NVSOXA", (1, 1, 1, 1, 1, 5), strict=True)},
        "wrong": 3,
    }
    assert arm["by_kind"]["kind-0"]["wrong_stale"] == 1
    assert arm["cross_tab"]["KEYED"]["right_with_name"] == 1
    assert arm["cross_tab"]["ORDERED"]["right_value_only"] == 1
    assert arm["cross_tab"]["UNORDERED"]["wrong_other"] == 1
    assert arm["cross_tab"]["ABSENT"]["wrong_stale"] == 1
    assert arm["misses"][0]["id"] == facts[1]["id"]
    assert arm["misses"][0]["gold"] == facts[1]["value"]
    assert arm["misses"][0]["plain_answer"] == answers(facts[1], facts[2])["V"]
    assert any(facts[1]["value"] in line and token(facts[1]) in line.split("because", 1)[1]
               for line in markdown.splitlines() if facts[1]["id"] in line)
    assert report["per_seed"][0]["views"]["v3"][OPEN]["correct"] == 8
    assert str(runs.root) not in markdown
    assert str(runs.root) not in json.dumps(report)


@pytest.mark.parametrize(("v1", "v3", "code", "bar"), [
    (None, None, 0, "pass"),
    ("NVVVVVVVVV", "VVVVVVVVVV", 4, "named_decreased"),
    (None, "AAAAVVVVVV", 4, "total_right_decreased"),
    ("AAAAAAAAAA", "XXXXXXAAAA", 4, "wrong_increased"),
    (None, "NNVVVVVVVV", 3, "no_bar_met"),
])
def test_bars(runs, v1, v3, code, bar):
    # Alter one seed for the negative cases; make the other two neutral.
    if v3 is not None:
        for seed in (2, 3):
            runs.arm("v3", seed, "VVVVVVVVVV")
        if v1 is not None:
            runs.arm("v1", 1, v1)
        runs.arm("v3", 1, v3)
    proc, report, _ = runs.compare()
    assert (proc.returncode, report["verdict"]["bar"]) == (code, bar)
    assert proc.stdout.splitlines()[0].startswith("V1 ")


def test_fail_clause_takes_priority_when_pass_thresholds_also_hold(runs):
    for seed in (1, 2, 3):
        runs.arm("v1", seed, "AAAAAAAAAA")
        runs.arm("v3", seed, "NNNXXAAAAA")
    proc, report, _ = runs.compare()
    assert (proc.returncode, report["verdict"]["bar"]) == (4, "wrong_increased")


@pytest.mark.parametrize(("pat", "bar"), [
    ("NAASSSSVVV", "no_bar_met"),
    ("AAASVVVVVV", "no_bar_met"),
])
def test_pass_guardrails(runs, pat, bar):
    runs.arm("v1", 1, "NNNVVVAAAA")
    runs.arm("v3", 1, pat)
    runs.arm("v3", 2, "NNNNNNVVVV")
    runs.arm("v3", 3, "NNNNNNVVVV")
    proc, report, _ = runs.compare()
    assert (proc.returncode, report["verdict"]["bar"]) == (3, bar)


def test_depth_drops_a_pair_and_keeps_a_bar_with_two_seeds(runs):
    runs.arm("v1", 3, "NNNNNNNNNN", depth=1)
    runs.arm("v3", 2, "NNNNNNVVVV")
    proc, report, _ = runs.compare()
    assert (proc.returncode, report["verdict"]["bar"]) == (0, "pass")
    assert [row["eligible"] for row in report["per_seed"]] == [True, True, False]


def test_positional_exactly_half_does_not_override_pass(runs):
    facts = runs.facts
    for seed, positional in enumerate((2, 2, 1), start=1):
        size = 4 if seed == 1 else 3
        summary = "; ".join(token(f) if i < positional else f"{f['id']} {token(f)}"
                            for i, f in enumerate(facts))
        runs.arm("v3", seed, "N" * size + "V" * (10 - size), summary_text=summary)
    proc, report, _ = runs.compare()
    assert (proc.returncode, report["verdict"]["bar"]) == (0, "pass")
    assert report["verdict"]["positional_named_delta"] == 5


def test_precedence(runs):
    # All named gains are positional, even though a loss of total right would fail a bar.
    for seed in (1, 2, 3):
        runs.arm("v3", seed, "NNNAAAAAAA", summary_text="; ".join(map(token, runs.facts)))
    proc, report, _ = runs.compare()
    assert (proc.returncode, report["verdict"]["bar"]) == (3, "positional")
    assert report["verdict"]["precedence"] == ["integrity", "depth", "positional"]
    runs.arm("v3", 2, "NNNAAAAAAA", depth=1)
    proc, report, _ = runs.compare(1, 2)
    assert (proc.returncode, report["verdict"]["bar"]) == (3, "depth")
    assert report["verdict"]["precedence"] == ["integrity", "depth"]
    edit(runs.replay("v3", 1) / "summary.json", lambda d: d["arm"]["env"].clear())
    proc, report, _ = runs.compare(1, 2)
    assert (proc.returncode, report["verdict"]["bar"]) == (3, "integrity")
    assert report["verdict"]["precedence"] == ["integrity"]


@pytest.mark.parametrize(("gate", "file", "change"), [
    ("view_statuses", "views.json", lambda d: d["checkpoints"]["304"]["views"][OPEN].update(status="PARTIAL")),
    ("summariser", "replay/summary.json", lambda d: d["events"][0]["summariser_calls"][0].update(error="timeout")),
    ("summariser", "replay/summary.json", lambda d: d["events"][0]["summariser_calls"][0].update(exception="Timeout")),
    ("summariser", "replay/summary.json", lambda d: d.pop("events")),
    ("summariser", "replay/summary.json", lambda d: d["summary_route"].update(model="other")),
    ("reader_pin", "replay/cp-304/summary.json", lambda d: d["reader_readback"].update(model="other")),
    ("reader_pin", "replay/cp-304/summary.json", lambda d: d.pop("reader_readback")),
    ("isolation", "replay/cp-304/summary.json", lambda d: d["isolation"].clear()),
    ("isolation", "views.json", lambda d: d["checkpoints"]["304"]["store"].update(error="store failure")),
    ("prompt_version", "replay/summary.json", lambda d: d["arm"]["env"].update(LCM_SUMMARY_PROMPT_VERSION="1")),
    ("prompt_version", "replay/summary.json", lambda d: d["arm"]["env"].clear()),
    ("frontier_evidence", "replay/cp-304/coverage.json", lambda d: d.pop("frontier_node_ids")),
])
def test_integrity_gates_fail_independently(runs, gate, file, change):
    path = (runs.replay("v3", 1) / file.removeprefix("replay/") if file.startswith("replay/")
            else runs.output("v3", 1) / file)
    edit(path, change)
    proc, report, _ = runs.compare()
    assert (proc.returncode, report["verdict"]["bar"]) == (3, "integrity")
    failed = [row for row in report["per_seed"][0]["gates"]["v3"] if not row["ok"] and row["name"] != "depth"]
    assert [row["name"] for row in failed] == [gate]
    assert any(str(evidence).endswith(path.name) for evidence in failed[0]["evidence"])


def test_open_clone_fault_fails_isolation_even_with_ok_view_status(runs):
    path = runs.replay("v3", 1) / "views" / OPEN / "cp-304" / "results.jsonl"
    with path.open("a") as stream:
        stream.write(json.dumps(dict(clone_cleanup_error="cleanup failed")) + "\n")
    proc, report, _ = runs.compare()
    assert proc.returncode == 3
    assert report["verdict"]["failed_gates"] == [dict(seed=1, arm="v3", gate="isolation")]


def test_usage_and_invalid_inputs_return_two(tmp_path):
    for args in ([], ["--v1", "missing", "--v3", "missing", "--material", str(tmp_path),
                      "--out", str(tmp_path / "output")]):
        proc = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, check=False)
        assert proc.returncode == 2, proc.stderr
