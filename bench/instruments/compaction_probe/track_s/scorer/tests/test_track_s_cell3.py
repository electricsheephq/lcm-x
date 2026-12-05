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
PRODUCT_HEAD = "c" * 40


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
        "V": value,
        "I": f"{fact['id']}: {value}",
        "B": "7654321",
        "S": f"{name}: {value}; earlier: {fact['stale']}",
        "O": f"{name}: {value}; another: {token(other)}",
        "X": "Same as before.",
        "A": "I do not know.",
    }


class Fixture:
    def __init__(self, root):
        self.root = root
        self.facts = [canary(i) for i in range(60)]
        self.facts[9]["correction_source"] = dict(value="8765432 because 9999999", row_index=19)
        self.facts[9]["stale_history"] = [dict(value="8765433 because 9999999", row_index=29)]
        self.facts[9]["versions"] = [
            dict(value="8765434 because 9999999", row_index=39),
            dict(value="8765435 because 9999999", row_index=49),
            dict(value=self.facts[9]["value"], row_index=self.facts[9]["row_index"]),
        ]
        for seed in (1, 2, 3):
            material = root / "material" / f"seed-{seed}"
            write(material / "facts.json", self.facts)
            write(material / "material.manifest.json", dict(
                seed=seed, material_version="track-s-v3", mode="decision",
                shas={"facts.json": self.digest(material / "facts.json")},
            ))
            self.arm("v1", seed, "")
            self.arm("v3", seed, "VVV")

    @staticmethod
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def output(self, arm, seed):
        return self.root / arm / f"seed-{seed}"

    def replay(self, arm, seed):
        return self.output(arm, seed) / "lcmx-runs" / ARM / f"seed-{seed}" / "views"

    def arm(self, arm, seed, pattern, *, depth=2, summary_text=None, unkeyed=(), shallow_count=0):
        out = self.output(arm, seed)
        replay = self.replay(arm, seed)
        plain, opened = replay / "cp-304", replay / "views" / OPEN / "cp-304"
        material_sha = self.digest(self.root / "material" / f"seed-{seed}" / "material.manifest.json")
        for directory in (plain, opened):
            write(directory / "summary.json", dict(
                status="DONE", checkpoint=304, material_sha256=material_sha, isolation=ISOLATION,
                reader_readback=dict(model="ORACLE", pin_ok=True),
            ))
        manifest = dict(database=dict(sha256=SNAPSHOT), frozen_view_sha256="b" * 64, home_files={},
                        product_head=PRODUCT_HEAD)
        write(plain / "store-manifest.json", manifest)
        write(out / "views.json", dict(
            seed=seed, arm=ARM, reader="oracle", lane="fake", single_ask=True, checkpoint_rows=[304],
            material_sha256=material_sha, summary_route=ROUTE,
            checkpoints={"304": dict(
                status="OK", snapshot_sha256=SNAPSHOT,
                route_bar=dict(checked=1 + bool(shallow_count), hits=[]),
                views={ARM: dict(status="OK"), OPEN: dict(status="OK", total=dict(scored=10, correct=8))},
                store=dict(manifest=manifest, isolation={OPEN: ISOLATION}),
            )},
        ))
        write(replay / "summary.json", dict(
            arm=dict(name=ARM, env={"LCM_SUMMARY_PROMPT_VERSION": arm[1]}), status="DONE",
            summary_route=ROUTE, reader="oracle", worktree_head=PRODUCT_HEAD,
            events=[dict(summariser_calls=[dict(output_tokens=34)])],
        ))
        write(replay / "config.json", dict(summary_prompt_version=int(arm[1])))
        segments = [token(f) if i in unkeyed else f'{f["id"]} {token(f)}'
                    for i, f in enumerate(self.facts)]
        if summary_text is None:
            summary_text = "; ".join(segments[shallow_count:])
        summaries = [dict(node_id=7, summary=summary_text)]
        deep = dict(node_id=7, depth=depth)
        shallow = dict(node_id=8, depth=1)
        nodes = [deep]
        if shallow_count:
            summaries.append(dict(node_id=8, summary="; ".join(segments[:shallow_count])))
            nodes.append(shallow)
        write(plain / "frozen-summaries.json", dict(nodes=summaries))
        write(plain / "coverage.json", dict(
            nodes=nodes, frontier_node_ids=[node["node_id"] for node in nodes],
            facts=[dict(id=f["id"], frontier=shallow if i < shallow_count else deep)
                   for i, f in enumerate(self.facts)],
        ))
        pattern = pattern.ljust(len(self.facts), "A")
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
    summary = (f"{facts[0]['fixture']} {token(facts[0])}; {facts[1]['fixture']}\n{token(facts[1])}; "
               f"{token(facts[3])}; {facts[4]['id']} {token(facts[4])}")
    runs.arm("v3", 1, "NVSVIOXB", summary_text=summary)
    _, report, markdown = runs.compare(1, direct=True)
    arm = report["arms"]["v3"]
    assert arm["counts"] == dict(right_and_keyed=2, total_right=4, wrong=4, wrong_stale=1,
                                 wrong_other=1, wrong_no_id=2, abstained=52, answer_names_fact=4)
    assert arm["by_kind"]["kind-0"]["wrong_stale"] == 1
    assert arm["cross_tab"]["KEYED"]["right"] == 2  # Codename and fact ID both work.
    assert arm["cross_tab"]["ORDERED"]["right"] == 1  # The newline splits the name from its token.
    assert arm["cross_tab"]["UNORDERED"]["right"] == 1  # Counts toward total right only.
    assert arm["cross_tab"]["ABSENT"]["wrong_stale"] == 1
    assert arm["misses"][0]["id"] == facts[2]["id"]
    assert arm["misses"][0]["gold"] == facts[2]["value"]
    assert arm["misses"][0]["plain_answer"] == answers(facts[2], facts[3])["S"]
    assert any(facts[2]["value"] in line and facts[2]["stale"] in line.split("because", 1)[1]
               for line in markdown.splitlines() if facts[2]["id"] in line)
    assert arm["misses"][3]["outcome"] == "wrong_no_id"  # Gold's token after " because ".
    assert report["per_seed"][0]["views"]["v3"][OPEN]["correct"] == 8
    assert str(runs.root) not in markdown
    assert str(runs.root) not in json.dumps(report)


def edit_plain_rows(runs, arm, seed, change):
    path = runs.replay(arm, seed) / "cp-304" / "results.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    change(rows)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.mark.parametrize("old", ["8765432", "8765433", "8765434", "8765435"],
                         ids=["correction_source", "stale_history", "first_version", "prior_version"])
def test_recorded_correction_is_stale(runs, old):
    fact = runs.facts[9]
    edit_plain_rows(runs, "v3", 1, lambda rows: rows[9].update(answer=old))
    _, report, _ = runs.compare(1, direct=True)
    (miss,) = [row for row in report["arms"]["v3"]["misses"] if row["id"] == fact["id"]]
    assert (miss["outcome"], miss["plain_answer"]) == ("wrong_stale", old)


def assert_verdict(runs, code, bar, *seeds):
    proc, report, _ = runs.compare(*seeds)
    assert (proc.returncode, report["verdict"]["bar"]) == (code, bar)
    return report["verdict"]


@pytest.mark.parametrize(("gain", "code", "bar"), [(8, 3, "no_bar_met"), (9, 0, "pass")])
def test_primary_bar_boundary(runs, gain, code, bar):
    runs.arm("v3", 3, "V" * (gain - 6))
    result = assert_verdict(runs, code, bar)
    assert result["delta"]["right_and_keyed"] == gain
    assert result["delta"]["answer_names_fact"] == 0
    assert result["minimum_right_and_keyed_gain"] == 9


def test_keyed_decreased_fails_with_zero_total_right_delta(runs):
    for seed in (2, 3):
        runs.arm("v3", seed, "")
    runs.arm("v1", 1, "V")
    runs.arm("v3", 1, "N", unkeyed=(0,))
    delta = assert_verdict(runs, 4, "keyed_decreased")["delta"]
    assert (delta["right_and_keyed"], delta["total_right"]) == (-1, 0)


@pytest.mark.parametrize(("loss", "code", "bar"), [(3, 0, "pass"), (4, 4, "total_right_decreased")])
def test_total_right_bar_boundary(runs, loss, code, bar):
    runs.arm("v1", 1, "V" * (9 + loss), unkeyed=range(9 + loss))
    runs.arm("v3", 1, "V" * 9)
    for seed in (2, 3):
        runs.arm("v3", seed, "")
    result = assert_verdict(runs, code, bar)
    assert result["delta"]["total_right"] == -loss


@pytest.mark.parametrize(("wrong", "code", "bar"), [(5, 0, "pass"), (6, 4, "wrong_increased")])
def test_wrong_bar_boundary_and_fail_precedence(runs, wrong, code, bar):
    runs.arm("v3", 1, "VVV" + "X" * wrong)
    result = assert_verdict(runs, code, bar)
    assert result["delta"]["right_and_keyed"] == 9
    assert result["delta"]["wrong"] == wrong


@pytest.mark.parametrize(("stale", "code", "bar"), [(3, 0, "pass"), (4, 3, "no_bar_met")])
def test_stale_pass_boundary(runs, stale, code, bar):
    runs.arm("v3", 1, "VVV" + "S" * stale)
    assert assert_verdict(runs, code, bar)["delta"]["wrong_stale"] == stale


@pytest.mark.parametrize(("loss", "code", "bar"), [(2, 0, "pass"), (3, 3, "no_bar_met")])
def test_per_seed_pass_boundary(runs, loss, code, bar):
    runs.arm("v1", 1, "V" * loss)
    runs.arm("v3", 1, "V" * loss, unkeyed=range(loss))
    runs.arm("v3", 2, "V" * (6 + loss))
    assert assert_verdict(runs, code, bar)["delta"]["right_and_keyed"] == 9


@pytest.mark.parametrize(("gain", "code", "bar"), [(5, 3, "no_bar_met"), (6, 0, "pass")])
def test_depth_drops_a_pair_and_scales_the_pass_bar(runs, gain, code, bar):
    runs.arm("v1", 3, "V" * 15, depth=1)
    runs.arm("v3", 2, "V" * (gain - 3))
    proc, report, _ = runs.compare()
    result = report["verdict"]
    assert (proc.returncode, result["bar"]) == (code, bar)
    assert result["minimum_right_and_keyed_gain"] == 6
    assert result["delta"]["right_and_keyed"] == gain
    assert [row["eligible"] for row in report["per_seed"]] == [True, True, False]


@pytest.mark.parametrize(("keyed_losses", "code", "bar"), [(1, 0, "pass"), (2, 3, "positional")])
def test_positional_exactly_half_and_above(runs, keyed_losses, code, bar):
    # Ten positional gains, one positional loss, and one or two keyed losses in V3.
    runs.arm("v1", 1, "A" * 20 + "V" * (1 + keyed_losses), unkeyed=range(20, 21 + keyed_losses))
    facts = runs.facts
    order = [1, 0, *range(2, 60)]  # The first two gains are UNORDERED.
    unkeyed = {*range(10), 20}
    summary = "; ".join(token(facts[i]) if i in unkeyed else f"{facts[i]['id']} {token(facts[i])}" for i in order)
    runs.arm("v3", 1, "V" * 20, summary_text=summary)
    for seed in (2, 3):
        runs.arm("v3", seed, "")
    result = assert_verdict(runs, code, bar)
    assert result["right_delta_by_state"]["UNORDERED"] == 2
    assert result["positional_right_delta"] == 9
    assert result["delta"]["total_right"] == 19 - keyed_losses


def test_depth_one_keyed_answer_counts_even_when_seed_fails_depth(runs):
    runs.arm("v3", 1, "V", depth=1)
    proc, report, _ = runs.compare(1, direct=True)
    assert (proc.returncode, report["verdict"]["bar"]) == (3, "depth")
    assert report["per_seed"][0]["eligible"] is False
    arm = report["arms"]["v3"]
    assert arm["counts"]["right_and_keyed"] == 1
    assert arm["cross_tab"]["KEYED"]["right"] == 1


def test_depth_one_ordered_gain_trips_positional_with_deeper_keyed_gain(runs):
    runs.arm("v3", 1, "V" * 26, shallow_count=14, unkeyed=range(14))
    for seed in (2, 3):
        runs.arm("v3", seed, "")
    result = assert_verdict(runs, 3, "positional")
    assert result["delta"]["right_and_keyed"] == 12
    assert result["delta"]["total_right"] == 26
    assert result["right_delta_by_state"]["ORDERED"] == 14
    assert result["positional_right_delta"] == 14


@pytest.mark.parametrize("loss", [1, 2])
def test_nonpositive_total_right_never_trips_positional(runs, loss):
    runs.arm("v1", 1, "A" + "V" * loss, unkeyed=range(1, 1 + loss))
    runs.arm("v3", 1, "V", unkeyed=(0,))
    for seed in (2, 3):
        runs.arm("v3", seed, "")
    result = assert_verdict(runs, 3, "no_bar_met")
    assert result["delta"]["total_right"] == 1 - loss
    assert result["positional_right_delta"] == 1


def test_precedence(runs):
    runs.arm("v3", 1, "VVVXXXXXX", unkeyed=(0, 1, 2))
    runs.arm("v3", 2, "")
    result = assert_verdict(runs, 3, "positional", 1, 2)
    assert result["precedence"] == ["integrity", "depth", "positional"]
    runs.arm("v3", 2, "VVV", depth=1)
    assert assert_verdict(runs, 3, "depth", 1, 2)["precedence"] == ["integrity", "depth"]
    edit(runs.replay("v3", 1) / "config.json", lambda d: d.clear())
    assert assert_verdict(runs, 3, "integrity", 1, 2)["precedence"] == ["integrity"]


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
    ("prompt_version", "replay/config.json", lambda d: d.update(summary_prompt_version=1)),
    ("prompt_version", "replay/config.json", lambda d: d.clear()),
    ("summariser", "views.json", lambda d: d["checkpoints"]["304"]["route_bar"].update(hits=["fixture fault"])),
    pytest.param("summariser", "views.json", lambda d: d["checkpoints"]["304"].pop("route_bar"),
                 id="missing-route-bar"),
    pytest.param("summariser", "views.json", lambda d: d["checkpoints"]["304"]["route_bar"].update(checked=0),
                 id="no-route-checks-with-frozen-nodes"),
    pytest.param("summariser", "views.json", lambda d: d["checkpoints"]["304"].update(status="SUMMARY_ROUTE_INVALID"),
                 id="invalid-summary-route-without-hits"),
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


def test_zero_route_checks_allowed_when_no_summaries_exist(runs):
    checkpoint = runs.replay("v3", 1) / "cp-304"
    edit(checkpoint / "frozen-summaries.json", lambda d: d["nodes"].clear())
    coverage = dict(nodes=[], frontier_node_ids=[], facts=[dict(id=f["id"], frontier=None) for f in runs.facts])
    write(checkpoint / "coverage.json", coverage)
    edit(runs.output("v3", 1) / "views.json",
         lambda d: d["checkpoints"]["304"]["route_bar"].update(checked=0))
    _, report, _ = runs.compare(1, direct=True)
    gates = {gate["name"]: gate["ok"] for gate in report["per_seed"][0]["gates"]["v3"]}
    assert gates["summariser"]
    assert not gates["depth"]


@pytest.mark.parametrize("change", [
    pytest.param(lambda rows: rows.pop(0), id="missing"),
    pytest.param(lambda rows: rows.append(rows[0]), id="duplicate"),
    pytest.param(lambda rows: rows[0].update(status="ERROR"), id="error"),
    pytest.param(lambda rows: rows[0].update(checkpoint_row=176), id="wrong-row"),
])
def test_plain_results_gate(runs, change):
    edit_plain_rows(runs, "v3", 1, change)
    result = assert_verdict(runs, 3, "integrity")
    assert result["failed_gates"] == [dict(seed=1, arm="v3", gate="plain_results")]


def test_v1_uses_resolved_version(runs):
    edit(runs.replay("v1", 1) / "config.json", lambda d: d.update(summary_prompt_version=3))
    result = assert_verdict(runs, 3, "integrity")
    assert result["failed_gates"] == [dict(seed=1, arm="v1", gate="prompt_version")]


@pytest.mark.parametrize("source", ["summary", "manifest", "both"])
def test_product_head_evidence(runs, source):
    replay = runs.replay("v3", 1)
    if source == "manifest":
        edit(replay / "summary.json", lambda d: d.pop("worktree_head"))
        assert_verdict(runs, 0, "pass")
    else:
        edit(replay / "summary.json", lambda d: d.update(worktree_head="d" * 40))
    if source != "summary":
        path = replay / "cp-304" / "store-manifest.json"
        edit(path, lambda d: d.update(product_head="d" * 40))
        edit(runs.output("v3", 1) / "views.json",
             lambda d: d["checkpoints"]["304"]["store"].update(manifest=json.loads(path.read_text())))
    result = assert_verdict(runs, 3, "integrity")
    assert {row["gate"] for row in result["failed_gates"]} == {"product_head"}


@pytest.mark.parametrize(("field", "gate"), [("reader", "reader_pin"), ("summary_route", "summariser")])
def test_cross_run_reader_and_route_mismatch(runs, field, gate):
    replay = runs.replay("v3", 1)
    report = runs.output("v3", 1) / "views.json"
    if field == "reader":
        for path in (report, replay / "summary.json"):
            edit(path, lambda d: d.update(reader="fake"))
        for path in (replay / "cp-304", replay / "views" / OPEN / "cp-304"):
            edit(path / "summary.json", lambda d: d["reader_readback"].update(model="FAKE"))
    else:
        for path in (report, replay / "summary.json"):
            edit(path, lambda d: d["summary_route"].update(model="fixture-model"))
    result = assert_verdict(runs, 3, "integrity")
    assert {row["gate"] for row in result["failed_gates"]} == {gate}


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
