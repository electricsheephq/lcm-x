"""All prepared sets use product summary and rollup builders and the reader path."""
import json
from types import SimpleNamespace

import pytest

from bench.instruments.history_card.rollup_card import run, score
from bench.instruments.history_card.rollup_card.tests.test_card import FixedReader, Prepared, mini, product  # noqa: F401


# Totals over ten histories: answer right off/on, none wrong off/on.
B2_COUNTS = {
    "B2 answer (mute)": (19, 79, 0, 20),
    "B2 none (mute)": (19, 80, 0, 21),
    "mute line 19": (19, 80, 0, 20),
    "relative line 20": (20, 79, 20, 21),
}
STORED = "PASS, short periods stored without a call"  # As in the product (512 tokens); the other cases ask for every period.
CASES = ("PASS", STORED, "B1", "B2 answer", "B2 none", "B3 week", "B3 month", "B4", "B5", "INCONCLUSIVE",
         "B3 week values", "B3 month values", *B2_COUNTS)


class ControlLane(Prepared):
    def __init__(self, manifest, arm, case):
        super().__init__(manifest, arm, copied=case == "B4")
        self.case = case

    def call(self, system, user, max_tokens):
        reply = super().call(system, user, max_tokens)
        source = "\n".join(user[0].splitlines()[1:-1])
        daily = any(label in system for label in ("Target ~5000 tokens.", "Maximum 2500 tokens."))
        facts = [fact for fact in self.manifest["facts"] if fact["value"] in source]
        if self.arm == "on" and self.case == "B5" and system.startswith("Summarize this conversation segment"):
            return SimpleNamespace(text="", meta=dict(prompt_tokens=len(source) // 4, completion_tokens=0))
        if self.arm == "on" and self.case == "B1" and daily:
            for fact in facts:
                value = fact["value"]
                reply.text = reply.text.replace(f"{fact['true']} {value} recorded.",
                                                f"2026-11-28 {value} recorded.\n2026-11-29 {value} recorded.")
        if self.arm == "off" and self.case == "INCONCLUSIVE" and daily:
            for fact in facts:
                reply.text = reply.text.replace(f"{fact['value']} recorded.", f"{fact['true']} {fact['value']} recorded.")
        if self.case.startswith("B3 ") and not daily:
            kind = "month" if source.startswith("[Week ") else "week"
            target = self.case.split()[1]
            values_gate = self.case.endswith("values")
            if self.arm == "on" and target == "week" and kind == "month" and self.manifest["expected"]["week"][0] in source:
                # Intentionally supply the month with the original facts to isolate the week gate.
                lines = [f"{f['true']} {f['value']} recorded." for f in self.manifest["facts"]]
            elif facts and ((kind == target and (self.arm == "on" or values_gate)) or
                            (values_gate and self.arm == "off" and kind == "week")):
                # The old arm can copy a short week into the month without a call.
                # Both old higher levels therefore carry undated values in values controls.
                if values_gate and self.arm == "on":
                    lines = ["The outline and review materials describe the project accounts and their context. " * (4 if kind == "week" else 1)]
                else:
                    lines = [f"{f['value']} recorded." for f in facts]
                    if kind == "week":
                        lines.append("The project notes describe the project outline and review materials. " * 2)
            else:
                return reply
            tag = reply.text.splitlines()[0]
            reply.text = "\n".join([tag, *lines, "Expand for details about: project notes and review history.", "</lcm-summary>"])
        reply.meta["completion_tokens"] = len(reply.text) // 4
        return reply


class ControlReader(FixedReader):
    def __init__(self, manifest, arm, case):
        super().__init__(manifest)
        if arm == "on" and case in ("B2 answer", "B2 none"):
            for q in manifest["questions"]:
                if (q["answer"] == "none") == (case == "B2 none"):
                    self.answers[q["id"]] = "invalid"
        if case in B2_COUNTS:
            right_off, right_on, wrong_off, wrong_on = B2_COUNTS[case]
            right, wrong = (right_off, wrong_off) if arm == "off" else (right_on, wrong_on)
            # Spread each total across the ten seeds to exercise the paired interval too.
            right = right // 10 + (manifest["seed"] <= right % 10)
            wrong = wrong // 10 + (manifest["seed"] <= wrong % 10)
            answerable = [q for q in manifest["questions"] if q["answer"] != "none"]
            none = [q for q in manifest["questions"] if q["answer"] == "none"]
            for q in answerable[right:]:
                self.answers[q["id"]] = "none"
            for i, q in enumerate(none[:wrong]):
                self.answers[q["id"]] = manifest["facts"][0]["value"] if i == 0 else "invalid"

    def ask(self, system, view, turns, replies):
        # Exercise the JSON reader adapter and the actual tool response for every set.
        assert "sections" in json.loads(view[0]["content"])
        return super().ask(system, view, turns, replies)


@pytest.mark.usefixtures("product")
def test_controls(tmp_path, capsys, monkeypatch):
    from hermes_lcm import rollup_builder
    results = {case: [] for case in CASES}
    for seed in range(1, 11):
        manifest = mini(seed)
        work = tmp_path / str(seed)
        work.mkdir()
        ledger = run.Ledger(work / "attempts.json")
        summary = run.summarise(manifest, work, ledger, dict(stage="summarise", seed=seed), prepared=Prepared(manifest))
        original = work / summary["store"]
        run.check(manifest, original, summary)
        for case in CASES:
            target = work / case
            target.mkdir()
            monkeypatch.setattr(rollup_builder, "_OWN_TEXT_MAX_TOKENS", 512 if case == STORED else 0)
            built = run.build(manifest, original, target, ledger, dict(stage="build", seed=seed),
                              prepared=lambda arm: ControlLane(manifest, arm, case))
            stored = {row["kind"] for row in built["on"]["rollups"]
                      if row["ready"] and not any(attempt["calls"] for attempt in row["attempts"])}
            assert stored == ({"week", "month"} if case == STORED else set())
            reads = run.read(manifest, {arm: target / built[arm]["store"] for arm in run.ARMS}, target,
                             ledger, dict(stage="read", seed=seed), prepared=lambda arm: ControlReader(manifest, arm, case))
            if case == "B4":
                assert any("copied rollup input" in row["reason"] for row in built["on"]["rollups"])
            if case == "PASS":
                assert all(row["ready"] for arm in run.ARMS for row in built[arm]["rollups"])
                assert all(any(s["period_kind"] == "week" for s in r["sections"] if s["kind"] == "rollup")
                           for arm in run.ARMS for r in reads[arm]["readings"])
            results[case].append(tuple(score.measure(manifest, dict(built[arm], answers=reads[arm]["answers"])) for arm in run.ARMS))
    for case, pairs in results.items():
        result = score.bars(pairs)
        expected = case if case in ("PASS", "INCONCLUSIVE") else "MISS"
        if case in (STORED, "mute line 19", "relative line 20"):
            expected = "PASS"
        missed = [case] if expected == "MISS" else []
        counts = tuple(result[key] for key in ("answer_right_off", "answer_right_on", "none_wrong_off", "none_wrong_on"))
        form = "mute" if case in B2_COUNTS and B2_COUNTS[case][0] < 20 else "relative"
        assert result["b2_form"] == form
        if case in B2_COUNTS:
            assert counts == B2_COUNTS[case]
        with capsys.disabled():
            print(case, result["verdict"], result["missed"], result["false_off"], result["false_on"], form, counts)
        assert (result["verdict"], result["missed"]) == (expected, missed), result


def test_equal_false_counts_and_empty_days():
    arm = dict(false=4, empty_false=0, answers=dict(answer_right=40, none_right=20), kept=dict(day=4, week=4, month=4),
               eligible=dict(day=4, week=4, month=4), present=dict(day=4, week=4, month=4), expected=20, missing=[], attempts=10)
    # The total ratio passes (12/40), but three tied histories do not improve.
    result = score.bars([(arm, dict(arm, false=0))] * 7 + [(arm, arm)] * 3)
    assert result["false_off"] == 40 and result["false_on"] == 12
    assert result["improved"] == 7 and result["missed"] == ["B1"]
    with_empty = score.bars([(dict(arm, empty_false=i), dict(arm, false=0, empty_false=2 * i))
                             for i in range(7)] + [(dict(arm, empty_false=8), dict(arm, empty_false=3))] * 3)
    assert (with_empty["empty_false_off"], with_empty["empty_false_on"]) == (45, 51)
    assert with_empty["gates"] == result["gates"] and with_empty["verdict"] == result["verdict"]

    manifest = mini(1)
    value = manifest["facts"][0]["value"]
    rows = [dict(kind=kind, start=start, ready=True, reason="", text="")
            for kind, starts in manifest["expected"].items() for start in starts]
    rows[0]["text"] = f"{value} on 2026-11-28. {value} on 2026-11-28."
    empty = dict(kind="day", start="2026-11-26", ready=True, reason="", text=f"{value} on 2026-11-29.")
    measured = score.measure(manifest, dict(rollups=rows, empty_days=[empty], answers={}, attempts=0))
    assert (measured["false"], measured["empty_false"], measured["empty_ready"]) == (1, 1, 1)
