"""One install, one life: does everything work together the way LCM-X comes out of the box? (#1246)

A real Hermes loads LCM-X. No setting of LCM-X is changed. Within two made-up weeks one person

- fills a chat until it is compacted, and lets the agent read a large file in it;
- comes back after a restart, starts another chat (/new), changes a decision there, and goes back (/resume);
- comes back after a second restart, in a third chat, and asks;
- goes on in the first chat on another day, branches it (/branch) and talks there until the branch is compacted too;
- asks in the branch, some days later, what was said on that day.

Every line of ``STEPS`` is one test. A question counts as answered when LCM-X's tool hands over the right message: no model
judges. What is made up, and why, stands at the top of ``one_install_probe.py``. Of the days of a chat only the day of the
branch is asked for; weeks and months are not.

``KNOWN`` names the steps that do not work yet, with their issue and how the fault looks. It may only get shorter: a step
that begins to work turns red until its line is taken out, and so does a step that fails in another way than the known
one. ``KNOWN_AT_TIMES`` is for a fault that depends on how fast the machine is: it only counts as known when the answer
itself names the reason.
"""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any

import pytest

from tests import one_install_probe as life
from tests.test_real_host_bypass_cooldown_wire import _hermes_python

_REPO = Path(__file__).resolve().parents[1]
DAYS = {"first": 1_794_301_200, "second": 1_794_560_400, "last": 1_794_819_600,  # 10, 13 and 16 November 2026, 09:00 UTC
        "branch": 1_795_078_800, "after": 1_795_338_000}  # the 19th and the 22nd

KNOWN = {  # step: what is known about it, how the fault looks
    "branch_day_is_its_own": ("#3809, a named limit of v0.35.0: the day of a branch also tells what the copied summaries tell",
                              lambda week: bool(set(_told(week)) & set("ABD"))),
    "branch_dates": ("#3809, a named limit of v0.35.0: a copied answer shows the day of the branch as `stored`",
                     lambda week: "2026-11-19" in _plumber_days(week)),
}
KNOWN_AT_TIMES = {  # step: the answer, what it says when the fault is there, since when
    "fact_in_other_words": ("meaning", "catching up", "since #1956: right after another question the search by meaning is off for "
                            "all chats, until the newest messages are read"),
}
# Both together; may only go down. It rose from 1 to 3 once, when the two steps for a branched chat came in: they are new
# steps for faults that were there before, not new faults.
MOST_KNOWN = 3


def _hits(answer: Any) -> list[dict[str, Any]]:
    return [hit for key in ("hits", "results") for hit in (answer or {}).get(key) or []]


def _shown(hit: Any) -> str:
    """A hit as text, without the marks that LCM-X puts around the words it found."""
    return json.dumps(hit, ensure_ascii=False).replace(">>>", "").replace("<<<", "")


def _place(answer: Any, text: str) -> int | None:
    """Where the first hit stands that shows this text."""
    return next((n for n, hit in enumerate(_hits(answer)) if text in _shown(hit)), None)


def _day(hit: dict[str, Any]) -> str:
    return str(hit.get("event_time") or hit.get("stored") or "")[:10]


def _told(week: dict[str, Any]) -> str:
    """Which small talk LCM-X tells for the day of the branch: E and F are of that day, A, B and D are older."""
    return life.talk_in(json.dumps(week["after"]["answers"]["branch day"]))


def _plumber_days(week: dict[str, Any]) -> list[str]:
    """The answer stands in the third chat and as a copy in its branch: the day that each hit gives for it."""
    return [_day(hit) for hit in _hits(week["after"]["answers"]["plumber"]) if life.PLUMBER in _shown(hit)]


def every_turn_is_answered(week: dict[str, Any]) -> bool:
    """No turn is refused because the chat no longer fits the window of the model."""
    return all(day["answered"] and not day["refused"] for day in week.values())


def compacted(week: dict[str, Any]) -> bool:
    done = Counter(chat for day in week.values() for chat, status, *_ in day["compactions"] if status == "compacted")
    return done[life.CHAT] >= 1 and done[life.OTHER] >= 1


def stored_once(week: dict[str, Any]) -> bool:
    """Every word of the person and of the agent is stored exactly once, under the chat in which it was said."""
    said = [(life.CHAT, text) for text in (life.FIRST, life.OLD, life.VET)] + [(life.OTHER, life.NEW)]
    for chat, tag, turns in life.SMALL_TALK:
        said += [(chat, text) for number in range(turns) for text in life.talk(tag, number)]
    rows = Counter((chat, content) for chat, role, content in week["last"]["rows"] if role in ("user", "assistant"))
    return all(rows[line] == 1 and sum(count for (_, text), count in rows.items() if text == line[1]) == 1 for line in said)


def new_chat_is_empty(week: dict[str, Any]) -> bool:
    return life.talk("A", 40)[0] not in week["second"]["new_chat"] and life.FIRST not in week["second"]["new_chat"]


def goes_on_where_it_was(week: dict[str, Any]) -> bool:
    """Back in the old chat its last messages stand in the prompt, behind the summary of the older ones."""
    back = week["second"]["back"]
    return life.talk("B", 1)[0] in back and "Recent Summary" in back and life.NEW not in back


def said_before_the_compaction(week: dict[str, Any]) -> bool:
    return life.FIRST not in week["second"]["back"] and _place(week["second"]["answers"]["before"], life.FIRST) is not None


def fact_by_its_words(week: dict[str, Any]) -> bool:
    return _place(week["last"]["answers"]["words"], life.FIRST) is not None


def fact_in_other_words(week: dict[str, Any]) -> bool:
    answers = week["last"]["answers"]
    return _place(answers["meaning"], life.VET) is not None and _place(answers["meaning by words"], life.VET) is None


def fact_in_other_words_later(week: dict[str, Any]) -> bool:
    """The same question, asked again once every message is read for the search by meaning."""
    answers = week["last"]["answers"]
    return _place(answers.get("meaning later"), life.VET) is not None and _place(answers["meaning by words"], life.VET) is None


def decision_new_value(week: dict[str, Any]) -> bool:
    return _place(week["last"]["answers"]["decision"], life.NEW) is not None


def decision_new_before_old(week: dict[str, Any]) -> bool:
    answer = week["last"]["answers"]["decision"]
    new, old = _place(answer, life.NEW), _place(answer, life.OLD)
    return new is not None and (old is None or new < old)


def decision_dates(week: dict[str, Any]) -> bool:
    """Whoever sees both values also sees which one is from when."""
    hits = _hits(week["last"]["answers"]["decision"])
    days = {text: _day(hit)  # of the first hit: earlier answers stand behind it
            for text in (life.OLD, life.NEW) for hit in reversed(hits) if text in _shown(hit)}
    return days.get(life.NEW) == "2026-11-13" and days.get(life.OLD, "2026-11-10") == "2026-11-10"


def saved_output_found(week: dict[str, Any]) -> bool:
    return any(life.VALVE in _shown(hit) and hit.get("type") == "externalized" for hit in _hits(week["last"]["answers"]["output"]))


def saved_output_opened(week: dict[str, Any]) -> bool:
    """Opened at that place, the saved output can be read on beyond what the search showed."""
    opened = json.dumps(week["last"]["answers"].get("output opened"))
    return life.VALVE in opened and life.FURTHER_ON in opened


def branch_day_is_its_own(week: dict[str, Any]) -> bool:
    """Asked for the day of the branch, LCM-X tells of that day only. The older talk reached the branch in the copied summaries."""
    return bool(_told(week)) and set(_told(week)) <= set("EF")


def branch_dates(week: dict[str, Any]) -> bool:
    """An answer that was copied into a branch keeps its day. "On Tuesday" is another Tuesday three days later."""
    return "2026-11-16" in _plumber_days(week) and "2026-11-19" not in _plumber_days(week)


STEPS = {  # and the answers that a step looks at
    every_turn_is_answered: (), compacted: (), stored_once: (), new_chat_is_empty: (), goes_on_where_it_was: (),
    said_before_the_compaction: ("before",), fact_by_its_words: ("words",),
    fact_in_other_words: ("meaning", "meaning by words"), fact_in_other_words_later: ("meaning later", "meaning by words"),
    decision_new_value: ("decision",), decision_new_before_old: ("decision",), decision_dates: ("decision",),
    saved_output_found: ("output",), saved_output_opened: ("output", "output opened"),
    branch_day_is_its_own: ("branch day",), branch_dates: ("plumber",),
}


@pytest.fixture(scope="module")
def week(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    if not os.environ.get("LCM_REAL_HERMES_PYTHON"):  # an explicit opt-in, as real-host.yml sets it
        pytest.skip("set LCM_REAL_HERMES_PYTHON to a real Hermes runtime")
    host = _hermes_python()
    assert host is not None
    root = tmp_path_factory.mktemp("one-install")
    # each day is a process of its own: a restart lies between them
    days = {day: _live(*host, root, day, at) for day, at in DAYS.items()}
    print(_what_happened(root, days))
    if days["first"]["refused"]:  # is it the made-up clock? The same day once more with the real one.
        again = tmp_path_factory.mktemp("one-install-real-clock")
        print("THE FIRST DAY WITH THE REAL CLOCK", _what_happened(again, {"first": _live(*host, again, "first", time.time())}))
    return days


def _live(python: str, source: str | None, root: Path, day: str, at: float) -> dict[str, Any]:
    home, out = root / "hermes-home", root / f"{day}.json"
    if not home.exists():
        (home / "plugins").mkdir(parents=True)
        (home / "plugins" / "hermes-lcm-x").symlink_to(_REPO)
    run = subprocess.run(
        [python, "-B", str(_REPO / "tests/one_install_probe.py"), day, str(at), str(out)], cwd=source or None,
        capture_output=True, text=True, timeout=480, check=False,
        env={"HOME": str(root), "PATH": "/usr/bin:/bin", "HERMES_HOME": str(home), "TMPDIR": str(root), "TZ": "UTC",
             "HERMES_DISABLE_LAZY_INSTALLS": "1", "FASTEMBED_CACHE_PATH": str(root / "no-models")})
    assert run.returncode == 0, f"the {day} day broke off: {run.stdout[-2_000:]}{run.stderr[-4_000:]}"
    return json.loads(out.read_text(encoding="utf-8"))


def _what_happened(root: Path, days: dict[str, Any]) -> str:
    """For whoever reads a red run: turns, refusals, compactions and what LCM-X and Hermes logged about them."""
    log = (root / "hermes-home" / "compaction.log").read_text(encoding="utf-8").splitlines()
    lines = ["(chat, status, reason, turns answered, messages and tokens before, messages and tokens after)"]
    for day, found in days.items():
        lines += [f"{day}: {found['answered']} turns answered, {len(found['refused'])} refused {found['refused'][:3]}"]
        lines += [f"  {key}: {found[key]}" for key in ("copied", "day ready") if key in found]
        lines += [f"  {compaction}" for compaction in found["compactions"][:40]]
    return "\n".join([*lines, "LOG", *(line[:400] for line in log[:120])])


@pytest.mark.parametrize("step", STEPS, ids=lambda step: step.__name__)
def test_step(week: dict[str, Any], step: Any) -> None:
    works, name = step(week), step.__name__
    answers = {key: answer for day in week.values() for key, answer in day.get("answers", {}).items()}
    if not works and name in KNOWN_AT_TIMES:
        key, words, issue = KNOWN_AT_TIMES[name]
        if words in str(answers[key].get("degraded_reason")):
            pytest.xfail(issue)
    seen = [f"{key}: {json.dumps(answers.get(key), ensure_ascii=False)[:7_000]}" for key in STEPS[step]]
    seen += [f"{day}: vectors ready {found.get('vectors')}, compactions {found['compactions'][-4:]}" for day, found in week.items()]
    if name in KNOWN:
        issue, fault = KNOWN[name]
        assert not works, f"{name} works now: take it out of KNOWN and lower MOST_KNOWN"
        assert fault(week), "\n".join([f"{name} fails, but not as known ({issue})", *seen])
        pytest.xfail(issue)
    assert works, "\n".join([name, *seen])


def test_the_list_of_known_faults_only_gets_shorter() -> None:
    assert len(KNOWN) + len(KNOWN_AT_TIMES) == MOST_KNOWN
    assert {*KNOWN, *KNOWN_AT_TIMES} <= {step.__name__ for step in STEPS}


@pytest.mark.parametrize("step", STEPS, ids=lambda step: step.__name__)
def test_a_week_without_answers_passes_no_step(step: Any) -> None:
    """A tool that hands over nothing, or a wrong message, must never count as an answer."""
    wrong = {"hits": [{"snippet": "Something else was said.", "event_time": "2026-11-13T09:00:00Z"}]}
    answers = {name: wrong for names in STEPS.values() for name in names}
    full = life.talk("A", 40)[0] + life.FIRST
    days = {"answered": 0, "refused": [], "compactions": [], "answers": answers, "rows": [], "new_chat": full, "back": full}
    assert not step(dict.fromkeys(DAYS, days))


def test_the_branch_steps_tell_right_from_wrong() -> None:
    """Without a Hermes: each step is green for the right answer, and its known fault is seen only in the wrong one."""
    def week(told: str, *stored: str) -> dict[str, Any]:
        hits = [{"snippet": f">>>{life.PLUMBER[:3]}<<<{life.PLUMBER[3:]}", "stored": day} for day in stored]
        return {"after": {"answers": {"branch day": {"sections": [{"content": told}]}, "plumber": {"hits": hits}}}}

    right, wrong = week("[E03] [F11]", "2026-11-16", "2026-11-16"), week("[A07] [E03]", "2026-11-16", "2026-11-19")
    for step in (branch_day_is_its_own, branch_dates):
        fault = KNOWN[step.__name__][1]
        assert step(right) and not fault(right) and not step(wrong) and fault(wrong)
