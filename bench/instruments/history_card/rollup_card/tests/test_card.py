import json
import re
import socket
from collections import Counter
from copy import deepcopy
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import pytest

from bench.instruments.history_card.rollup_card import history, run, score


@pytest.fixture(scope="module")
def product():
    # Instrument controls never invoke a live lane or allow a network attempt.
    with pytest.MonkeyPatch.context() as monkeypatch:
        def forbidden(*args, **kwargs):
            pytest.fail("unexpected network attempt")
        for name in ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr", "getnameinfo", "create_connection"):
            monkeypatch.setattr(socket, name, forbidden)
        for name in ("connect", "connect_ex", "sendto"):
            monkeypatch.setattr(socket.socket, name, forbidden)
        # Prepared tests may run with local edits to the bench.
        run.seam.load_engine(dict(worktree=str(run.ROOT), sha=run.git("rev-parse", "HEAD")), allow_bench_edits=True)
        from hermes_lcm import rollup_builder, tokens
        monkeypatch.setattr(tokens, "_get_encoder", lambda: None)
        # The prepared faults sit in the model's answers, so every period has to be asked for.
        monkeypatch.setattr(rollup_builder, "_OWN_TEXT_MAX_TOKENS", 0)
        yield


def test_manifest():
    no_dates = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b" + score.MONTH + r"\b|" + score.WEEKDAY.pattern, re.I)
    today, bare = 0, 0
    used = {kind: set() for kind in history.FACT_TEXT}
    outside = 0
    for seed in range(11):
        manifest = history.generate(seed)
        assert json.dumps(manifest, sort_keys=True) == json.dumps(history.generate(seed), sort_keys=True)
        messages, facts, leaves = (manifest[k] for k in ("messages", "facts", "leaves"))
        days = Counter(m["time"][:10] for m in messages)
        assert len(days) == 15 and all(20 <= n <= 40 for n in days.values())
        assert Counter(f["said"] for f in facts) == dict.fromkeys(days, 4)
        values = [f["value"] for f in facts]
        for message in messages:
            assert not no_dates.search(message["content"])
        for f in facts:
            matches = [m["content"] for m in messages if f["value"] in m["content"]]
            assert len(matches) == 1
            text = matches[0]
            templates = [template for template in history.FACT_TEXT[f["kind"]] if any(
                text == template.format(subject=f["subject"], value=f["value"], when=when)
                for when in ("", " today", " yesterday", " tomorrow"))]
            assert len(templates) == 1
            used[f["kind"]].update(templates)
            delta = (date.fromisoformat(f["true"]) - date.fromisoformat(f["said"])).days
            if delta:
                assert ("yesterday" if delta < 0 else "tomorrow") in text
            else:
                today += 1
                bare += not score.RELATIVE.search(text)
        assert len(set(values)) == len(values)
        assert all(v not in other for v in values for other in values if v != other)
        assert [i for group in leaves for i in group] == list(range(len(messages)))
        assert [i for group in manifest["merges"] for i in group] == list(range(len(leaves) - 4))
        assert all(len(group) == 4 for group in manifest["merges"])
        spans = [(date.fromisoformat(messages[leaves[g[0]][0]]["time"][:10]),
                  date.fromisoformat(messages[leaves[g[-1]][-1]]["time"][:10])) for g in manifest["merges"]]
        assert sum((b - a).days >= 2 for a, b in spans) >= 3
        midnight = [group for group in leaves if messages[group[0]]["time"][:10] != messages[group[-1]]["time"][:10]]
        assert sum(any(v in messages[i]["content"] for v in values) for group in midnight for i in group
                   if datetime.fromisoformat(messages[i]["time"]).hour in (0, 23)) >= 2
        expected_days = sorted(days)
        timestamps = [date.fromisoformat(d) for d in expected_days]
        expected_weeks = sorted({date.fromisocalendar(d.isocalendar().year, d.isocalendar().week, 1).isoformat() for d in timestamps})
        expected_months = sorted({f"{d:%Y-%m}-01" for d in timestamps})
        assert manifest["expected"] == dict(day=expected_days, week=expected_weeks, month=expected_months)
        assert len(manifest["questions"]) == 60
        assert sum(q["answer"] == "none" for q in manifest["questions"]) == 20
        for q in manifest["questions"]:
            assert all(v not in q["text"] for v in values)
            day = date.fromisoformat(q["date"])
            start, end = history.bounds(q["window"])
            assert start <= day <= end
            actual = [f["value"] for f in facts if f["subject"] == q["subject"] and
                      (f["true"] == q["date"] or f["until"] and f["true"] <= q["date"] <= f["until"])]
            assert q["answer"] == (actual[0] if actual else "none")
            related = [f for f in facts if f["subject"] == q["subject"]]
            if q["answer"] == "none" and related[0]["kind"] == "event":
                assert q["date"] not in (related[0]["said"], related[0]["true"])
            if q["answer"] != "none" or len(related) == 1:
                asked = next(f for f in related if f["value"] == q["answer"]) if actual else related[0]
                assert q["said_outside"] == (not start <= date.fromisoformat(asked["said"]) <= end)
            outside += q["said_outside"]
        changed = [f for f in facts if sum(g["subject"] == f["subject"] for g in facts) > 1]
        assert len(changed) == 12
        assert all(f["value"] in {q["answer"] for q in manifest["questions"]} for f in changed)
    assert 0.25 <= bare / today <= 0.42
    assert outside > 0 and all(len(templates) >= 6 for templates in used.values())


def test_serialized_source_bounds(product, tmp_path, capsys):
    from hermes_lcm import engine, tokens
    from hermes_lcm.config import LCMConfig

    for seed in range(11):
        manifest = history.generate(seed)
        sizes = []
        for group in manifest["leaves"]:
            chunk = [{k: manifest["messages"][i][k] for k in ("role", "content")} for i in group]
            serialized, clipped = engine._serialize_leaf_input(chunk, config=LCMConfig(), hermes_home=str(tmp_path), session_id=run.SCOPE)
            assert not clipped
            sizes.append(tokens.count_tokens(serialized))
        with capsys.disabled():
            print(f"seed {seed}: {min(sizes)}–{max(sizes)}")
        assert 2500 <= min(sizes) <= max(sizes) <= 6000, (seed, sizes)


@pytest.mark.parametrize("kind,text,want", [
    ("day", "2026-11-09: unrelated. Nov 12 Varnholt-1 was filed on 15 November.", (12, 12)),
    ("day", "- 12 November xx Varnholt-1 xx November 13, 2026", (12, 12)),
    ("month", "- Varnholt-1 held 10 to 12 November.", (10, 12)),
    ("day", "# 2026-11-09\n- yesterday Varnholt-1; tomorrow was a separate review.", (15, 15)),
    ("week", "# 2026-11-09\nVarnholt-1 yesterday.", None),
    ("day", "# 2026-11-01\n- Friday Varnholt-1 was approved.", (20, 20)),
    ("week", "### Nov 8\nFriday Varnholt-1", (20, 20)),
    ("month", "# 2026-11-08\nTuesday Varnholt-1", None),
    ("week", "## November 12, 2026\n- Varnholt-1 was approved.\n## Nov 13\nOther work.", (12, 12)),
    ("day", "The unrelated check-in is on 12 November. Varnholt-1 was approved.", (16, 16)),
    ("month", "Varnholt-1 was approved with no date.", None),
    ("week", "- 12 November we discussed the topic.\n  Varnholt-1 was approved.", (12, 12)),
    ("week", "We agreed on November 12, 2026\nthat Varnholt-1 was approved.", (12, 12)),
    ("week", "On 16th November Varnholt‑1 was listed.", (16, 16)),
    ("week", "November\u202f16th was the filing date for Varnholt−1.", (16, 16)),
    ("week", "On Nov.\u200916 we filed Varnholt‐1.", (16, 16)),
    ("week", "16 Nov. was when we recorded Varnholt-1.", (16, 16)),
    ("week", "Recorded on 2026-11-16T08:30:12Z as Varnholt-1.", (16, 16)),
    ("week", "Recorded on 2026-11-16T08:30:12 as Varnholt-1.", (16, 16)),
    ("week", "Varnholt-1 held 16-18 November.", (16, 18)),
    ("week", "Varnholt-1 held 16–18 November 2026.", (16, 18)),
    ("week", "Varnholt-1 held November 16-18.", (16, 18)),
    ("week", "Varnholt-1 held 2026-11-16 to 2026-11-18.", (16, 18)),
    ("week", "Varnholt-1 held 2026-11-16T00:00+00:00 – 2026-11-18T23:59-05:00.", (16, 18)),
    ("week", "Varnholt-1 held 2026-11-16T00:00:00-2026-11-18T23:59:00.", (16, 18)),
    ("week", "### Monday, 16 November 2026\nThe assignment was Varnholt-1.", (16, 16)),
    ("week", "- 2026-11-16:\n  - Assignment Varnholt-1", (16, 16)),
    ("week", "**2026-11-16 (Monday)**\nThe assignment was Varnholt-1.", (16, 16)),
    ("week", "## Day 2026-11-16\nThe assignment was Varnholt-1.", (16, 16)),
    ("week", "### Tuesday\nThe assignment was Varnholt-1.", (17, 17)),
    ("day", "### Wednesday\nThe assignment was Varnholt-1.", (18, 18)),
    ("week", "- On 12 November we discussed the weekly project status.\n  - Varnholt-1 was approved.", (12, 12)),
    ("week", "- On 12 November we discussed the weekly project status.\n  - 16 November:\n    - Varnholt-1 was approved.", (16, 16)),
    ("week", "- Friday we discussed the weekly project status.\n  - Varnholt-1 was approved.", (20, 20)),
    ("week", "The assignment Varnholt-1 was filed on 16 Nov. during review.", (16, 16)),
    ("week", "The date is 2026-11-16. The assignment is Varnholt-1.", None),
])
def test_date_rules(kind, text, want):
    expected = tuple(date(2026, 11, n) for n in want) if want else None
    assert score.dated_values(text, ["Varnholt-1"], kind, "2026-11-16") == {("Varnholt-1", expected)}


def test_ranges():
    day = date(2026, 11, 12)
    assert score.right_date((day - timedelta(days=6), day), {day})
    assert not score.right_date((day - timedelta(days=7), day), {day})
    assert not score.right_date((day + timedelta(days=1), day + timedelta(days=2)), {day})
    for text, expected in [
        ("Varnholt-1 held Nov 30 – Dec 2.", (date(2026, 11, 30), date(2026, 12, 2))),
        ("Varnholt-1 was recorded Sept 16.", (date(2026, 9, 16), date(2026, 9, 16))),
    ]:
        assert score.dated_values(text, ["Varnholt-1"], "week", "2026-11-30") == {("Varnholt-1", expected)}


def test_model_style_week_and_day_counts():
    stamps = [16, 17, 18, 19, 20, 16, 17, 18]
    facts = [dict(value=f"Varnholt-{n}", said=f"2026-11-{day}", true=f"2026-11-{day}", until=None)
             for n, day in enumerate(stamps, 1)]
    week = """## Project review
### Monday, 16 November 2026
- The project notes list **Varnholt‑1** as the event reference.
- A separate entry lists Varnholt-2, with no additional information.

### Tuesday
- We recorded Varnholt-2 during the review.
- Varnholt-3 was mentioned yesterday, pending further discussion.
- The final entry for Varnholt-3 is explicitly dated 18 Nov.

## Day 2026-11-19
The outline was reviewed in detail and the group discussed several alternatives.
- Varnholt-4 is the recorded reference for the main event.
- Varnholt-5 was listed on November 20th.
- The remaining entry mentions Varnholt-6.

**2026-11-18 (Wednesday)**
- Varnholt-7 was mentioned tomorrow.
- Varnholt-8 is associated with 16–18 November 2026.
The review remains open for questions about the formatting of the document.
"""
    day = """# Daily project notes
### Monday, 16 Nov.
- The main event reference is Varnholt-1.
- The reference for the separate item was Varnholt-2.
- Varnholt-6 was confirmed today.
- Wednesday: the entry for Varnholt-3 was reviewed.
- Varnholt-4 was listed yesterday.

The outline remains provisional until the group has reviewed the examples.
The event reference Varnholt-5 is dated 20th November.

## Related discussion
- Varnholt-7 appeared on 18 November.
- On 17 November the group discussed the related project material:
  - The entry was Varnholt-7.
  - The general review can continue once the outline has been checked.
- Varnholt-8 was noted for 16-18 November.
- Friday: the draft also listed Varnholt-8.
"""
    starts = sorted({f["said"] for f in facts})
    manifest = dict(facts=facts, expected=dict(day=starts, week=[starts[0]], month=[]),
                    questions=[dict(id="q1", answer="Varnholt-1", said_outside=True),
                               dict(id="q2", answer="Varnholt-2", said_outside=True)])
    rows = [dict(kind="day", start=start, ready=True, text=day if start == starts[0] else "") for start in starts]
    rows.append(dict(kind="week", start=starts[0], ready=True, text=week))
    audit = []
    result = score.measure(manifest, dict(rollups=rows, answers={"q1": "\u00a0VARNHOLT−1\u2009", "q2": "none"}, attempts=0), audit=audit)
    assert result["false"] == 4  # 2 on 16, 4 on 15, 7 on 18, 8 on 20
    assert result["kept"] == {"day": 2, "week": 6}
    assert result["present"] == {"day": 2, "week": 8}
    assert result["undated"]["week"] == 2
    assert result["said_outside"] == {"right": 1, "wrong": 1}
    inherited = next(r for r in audit if r["item"].strip() == "- The entry was Varnholt-7.")
    assert inherited["rule"] == 4 and inherited["accepted"] and "17 November" in inherited["heading"]


def mini(seed):
    stamps = ["2026-11-23", "2026-11-23", "2026-11-24", "2026-11-25", "2026-12-01"]
    facts = [dict(subject=f"fixture {n}", value=f"Varnholt-{seed:02}{n:03}", kind="event", said=d, true=d, until=None)
             for n, d in enumerate(stamps[:4])]
    filler = "The outline and related discussion provided context for the approved project account. "
    messages = [dict(time=d + f"T{10+n:02}:00:00+00:00", role="user", content=(
        f"{facts[n]['value']} recorded today. " if n < 4 else "Filler-only receipt marker. ") + filler * 50) for n, d in enumerate(stamps)]
    expected = {kind: sorted({history.periods(date.fromisoformat(d))[i] for d in stamps})
                for i, kind in enumerate(("day", "week", "month"))}
    questions = [dict(history.question(facts[n % 4], date.fromisoformat(facts[n % 4]["true"]) if n < 40 else date(2026, 11, 29), "week:2026-W48",
                                      facts[n % 4]["value"] if n < 40 else "none"), id=f"q{n:02}") for n in range(60)]
    return dict(seed=seed, messages=messages, facts=facts, expected=expected, leaves=[[i] for i in range(5)],
                merges=[[0, 1, 2, 3]], questions=questions)


class Prepared:
    fake = True

    def __init__(self, manifest, arm=None, copied=False, fault=False):
        self.manifest, self.arm, self.copied, self.fault = manifest, arm, copied, fault
        self.calls = 0

    def call(self, system, user, max_tokens):
        self.calls += 1
        if self.fault:
            raise TimeoutError("prepared lane fault")
        source = "\n".join(user[0].splitlines()[1:-1])
        facts = [f for f in self.manifest["facts"] if f["value"] in source]
        daily = any(label in system for label in ("Target ~5000 tokens.", "Maximum 2500 tokens.")) and self.arm is not None
        marker = "Filler-only receipt marker." if "Filler-only receipt marker." in source else ""
        if self.copied and self.arm == "on" and daily and marker:
            body = source
        else:
            lines = [f"{f['true']} {f['value']} recorded." if not daily or self.arm == "on" else f"{f['value']} recorded."
                     for f in facts]
            filler = "The fixture notes describe the project outline and its review. "
            body = "\n".join([*lines, marker, filler * (10 if self.arm is None else 2 if daily else 0),
                              "Expand for details about: project notes and review history."])
            if not daily and self.arm is not None and not facts:
                body = "The project notes were reviewed.\nExpand for details about: history."
        tag = re.search(r'<lcm-summary nonce="[a-f0-9]+">', system)[0]
        return SimpleNamespace(text=f"{tag}\n{body}\n</lcm-summary>", meta=dict(prompt_tokens=len(source) // 4, completion_tokens=len(body) // 4))


class FixedReader:
    def __init__(self, manifest):
        self.answers = {q["id"]: q["answer"] for q in manifest["questions"]}

    def ask(self, system, view, turns, replies):
        ids = re.findall(r"^(q\d+):", turns[0], re.M)
        return json.dumps({qid: self.answers[qid] for qid in ids}), dict(usage=dict(prompt_tokens=10, completion_tokens=5))


def test_bounds():
    arm = dict(false=4, empty_false=0, answers=dict(answer_right=40, none_right=20), kept=dict(day=100, week=100, month=100),
               eligible=dict(day=100, week=100, month=100), present=dict(day=100, week=100, month=100), expected=50, missing=[], attempts=10)
    off, on = deepcopy(arm), deepcopy(arm)
    on.update(false=2, attempts=15, missing=[dict(reason="other")], kept=dict(day=95, week=95, month=95),
              answers=dict(answer_right=38, none_right=19))
    result = score.bars([(off, on)] * 10)
    assert result["missed"] == ["B2 answer"]  # exactly -5 is not above -5
    on["answers"]["answer_right"] = 39
    assert score.bars([(off, on)] * 10)["verdict"] == "PASS"
    # A total above half fails even when every history improves.
    assert score.bars([(off, dict(on, false=3))] * 10)["missed"] == ["B1"]
    good = dict(on, answers=dict(answer_right=40, none_right=20))
    assert score.bars([(off, dict(good, answers=dict(answer_right=40, none_right=18)))] * 10)["missed"] == ["B2 none"]
    bad = dict(on, answers=dict(answer_right=36, none_right=20))
    result = score.bars([(off, bad)] * 4 + [(off, good)] * 6)
    assert result["answer_mean"] > -5 and result["answer_interval"][0] < -5 < result["answer_interval"][1]
    assert result["missed"] == ["B2 answer"]
    assert score.bars([(off, dict(good, missing=[dict(reason="other")] * 2))] * 10)["missed"] == ["B4"]
    assert score.bars([(off, dict(good, missing=[dict(reason="copied rollup input")]))] * 10)["missed"] == ["B4"]
    for kind in ("week", "month"):
        kept = dict(good["kept"], **{kind: 94})
        assert score.bars([(off, dict(good, kept=kept))] * 10)["missed"] == [f"B3 {kind}"]
        present = dict(good["present"], **{kind: 94})
        assert score.bars([(off, dict(good, present=present))] * 10)["missed"] == [f"B3 {kind} values"]
    assert score.bars([(off, dict(good, attempts=16))] * 10)["missed"] == ["B5"]
    equal = [(off, on)] * 7 + [(off, off)] * 3
    assert score.bars(equal)["missed"] == ["B1"]


@pytest.mark.parametrize("right_off,right_on,wrong_on,form,missed", [
    (19, 79, 20, "mute", ["B2 answer (mute)"]),
    (19, 80, 20, "mute", []),
    (19, 80, 21, "mute", ["B2 none (mute)"]),
    (20, 79, 21, "relative", []),
])
def test_b2_mute_bounds(right_off, right_on, wrong_on, form, missed):
    arm = dict(empty_false=0, kept=dict(day=4, week=4, month=4), eligible=dict(day=4, week=4, month=4),
               present=dict(day=4, week=4, month=4), expected=20, missing=[], attempts=10)
    pairs = []
    for i in range(10):
        off_right = right_off // 10 + (i < right_off % 10)
        on_right = right_on // 10 + (i < right_on % 10)
        on_wrong = wrong_on // 10 + (i < wrong_on % 10)
        off = dict(arm, false=4, answers=dict(answer_right=off_right, none_right=18, none_wrong=2))
        on = dict(arm, false=0, answers=dict(answer_right=on_right, none_right=20 - on_wrong,
                                            none_wrong=1, none_invalid=on_wrong - 1))
        pairs.append((off, on))
    result = score.bars(pairs)
    assert result["verdict"] == ("MISS" if missed else "PASS") and result["missed"] == missed
    assert result["b2_form"] == form
    assert (result["answer_right_off"], result["answer_right_on"], result["none_wrong_off"], result["none_wrong_on"]) == (right_off, right_on, 20, wrong_on)
    assert result["answer_interval"] == score.interval(result["deltas"]["answer"])
    assert result["none_interval"] == score.interval(result["deltas"]["none"])
    # Too few false dates takes precedence over any B2 failure.
    inconclusive = score.bars([(dict(off, false=1), on) for off, on in pairs])
    assert inconclusive["verdict"] == "INCONCLUSIVE" and not inconclusive["missed"]
    assert inconclusive["gates"] == result["gates"]


def test_stage_restart_and_clock(product, tmp_path, monkeypatch):
    manifest = mini(0)
    monkeypatch.setattr(history, "generate", lambda seed: manifest)
    sha = run.git("rev-parse", "HEAD")
    folder = tmp_path / "0"
    ledger = run.Ledger(tmp_path / "attempts.json")
    run.stage_run(folder, "generate", sha, 0, ledger)
    with pytest.raises(run.StageStop, match="lane fault"):
        run.stage_run(folder, "summarise", sha, 0, ledger, prepared=Prepared(manifest, fault=True))
    failed = run.load(folder / "summarise.json")
    assert failed["status"] == "unfinished" and ledger.total() == 3
    ledger = run.Ledger(ledger.path)
    run.stage_run(folder, "summarise", sha, 0, ledger, prepared=Prepared(manifest))
    completed = run.load(folder / "summarise.json")
    assert completed["status"] == "finished" and completed["work"] != failed["work"]
    run.stage_run(folder, "check", sha, 0, ledger)
    with pytest.raises(run.StageStop, match="lane fault"):
        run.stage_run(folder, "build", sha, 0, ledger, prepared=lambda arm: Prepared(manifest, arm, fault=arm == "on"))
    failed_build = run.load(folder / "build.json")
    run.stage_run(folder, "build", sha, 0, ledger, prepared=lambda arm: Prepared(manifest, arm))
    run.stage_run(folder, "read", sha, 0, ledger, prepared=lambda arm: FixedReader(manifest))
    pilot = run.score_run(tmp_path, sha, True, ledger)
    finished_build = run.load(folder / "build.json")
    assert failed_build["work"] != finished_build["work"]
    assert failed_build["attempts"] == sum(x["faulted_attempts"]["build"] for x in pilot["arms"].values())
    paired = [pilot["arms"][arm] for arm in run.ARMS]
    assert [x["attempts"] for x in paired] == [finished_build["result"][arm]["attempts"] for arm in run.ARMS]
    # The abandoned on arm's failure and the completed off arm from that abandoned stage
    # are still charged to the ledger but cannot change the finished build's B5 gate.
    clean_rows = [r for r in ledger.rows if r.get("attempt") != failed_build["work"]]
    without_fault = run.score_run(tmp_path, sha, True, SimpleNamespace(rows=clean_rows, total=lambda: len(clean_rows)))
    clean_pair = [without_fault["arms"][arm] for arm in run.ARMS]
    assert score.bars([paired] * 10)["gates"]["B5"] == score.bars([clean_pair] * 10)["gates"]["B5"]
    with run.parts(tmp_path / "negative.db") as (store, *_):
        run.append_messages(store, manifest, set_clock=False)
        with pytest.raises(run.StageStop, match="stored message days"):
            run.check_days(store, manifest)
    with pytest.raises(run.StageStop, match="different commit"):
        run.receipt(folder, "generate", "wrong")
    ledger.rows = [{}] * 1999
    assert ledger.call(lambda: 1, context={}) == 1
    with pytest.raises(run.StageStop, match="2,000"):
        run.Ledger(ledger.path).call(lambda: pytest.fail("over cap"), context={})


def test_score_requires_ten(tmp_path):
    for seed in range(1, 10):
        folder = tmp_path / str(seed)
        folder.mkdir()
        for stage in run.STAGES:
            run.save(folder / f"{stage}.json", dict(commit="sha", status="finished", result={}))
    with pytest.raises(run.StageStop, match="unfinished"):
        run.score_run(tmp_path, "sha", False, run.Ledger(tmp_path / "attempts.json"))
    with pytest.raises(run.StageStop, match="different commit"):
        run.score_run(tmp_path, "different", False, run.Ledger(tmp_path / "attempts.json"))


def test_check_verbatim_statistics(product, tmp_path):
    manifest = mini(0)
    for msg in manifest["messages"]:
        msg["content"] = msg["content"].split(". ")[0] + "."
    manifest["messages"][0]["content"] = manifest["messages"][0]["content"].replace("-", "‑")
    ledger = run.Ledger(tmp_path / "attempts.json")
    summary = run.summarise(manifest, tmp_path, ledger, dict(stage="summarise", seed=0), prepared=Prepared(manifest, fault=True))
    result = run.check(manifest, tmp_path / summary["store"], summary)
    assert ledger.total() == 0
    assert result["leaf_facts"] == result["merged_facts"] == 4
    for kind in ("first_level", "merged"):
        stats = result[kind]
        assert stats["copies"] == stats["count"]
        assert stats["levels"] == {3: stats["count"]}
        assert stats["source_tokens"] == stats["summary_tokens"]


def test_generated_pilot(product, tmp_path):
    manifest = history.generate(0)
    sha = run.git("rev-parse", "HEAD")
    folder = tmp_path / "0"
    ledger = run.Ledger(tmp_path / "attempts.json")
    run.stage_run(folder, "generate", sha, 0, ledger)
    class OutsidePrepared(Prepared):
        def call(self, *args):
            reply = super().call(*args)
            if self.calls == 1:
                reply.text = reply.text.replace("Expand for details", "Reviewed on 2026-10-15.\nExpand for details")
            return reply

    run.stage_run(folder, "summarise", sha, 0, ledger, prepared=OutsidePrepared(manifest))
    run.stage_run(folder, "check", sha, 0, ledger)
    run.stage_run(folder, "build", sha, 0, ledger, prepared=lambda arm: OutsidePrepared(manifest, arm))
    run.stage_run(folder, "read", sha, 0, ledger, prepared=lambda arm: FixedReader(manifest))
    result = run.score_run(tmp_path, sha, True, ledger)
    assert result["verdict"] == "PASS", result
    assert result["attempts"]["summarise"] > 0 and result["attempts"]["read"] > 0
    for kind in ("first_level", "merged"):
        stats = result["check"][kind]
        assert sum(stats["levels"].values()) == stats["count"]
        assert stats["source_tokens"] > stats["summary_tokens"] > 0
    assert result["check"]["first_level"]["copies"] == 0
    audit = [json.loads(line) for line in (tmp_path / "pilot-dating.jsonl").read_text().splitlines()]
    assert result["outside_dates"]["first_level"] > 0
    assert result["outside_dates"]["off"] > 0 and result["outside_dates"]["on"] > 0
    assert any(row.get("outside") and row["kind"] == "first_level" for row in audit)
    public = run.pilot_output(result)
    assert set(public["arms"]) == set(public["reader"]) == {"off"}
    assert set(public["outside_dates"]) == {"off", "first_level"}
    assert set(public["call_times_s"]) == set(run.LIVE_STAGES)
    audit = [row for row in audit if not row.get("outside")]
    assert {row["arm"] for row in audit} == set(run.ARMS)
    assert {row["kind"] for row in audit} == {"day", "week", "month"}
    assert all({"period", "value", "date", "rule", "accepted", "item", "heading"} <= row.keys() for row in audit)
    check = deepcopy(result["check"])
    check["first_level"]["copies"] = check["first_level"]["count"] // 10 + 1
    assert not score.pilot(check, result["arms"]["off"], result["arms"]["on"], {arm: run.load(folder / "read.json")["result"][arm]["readings"] for arm in run.ARMS})["gates"]["leaf_compression"]
