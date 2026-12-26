"""One install, one life: does everything work together the way LCM-X comes out of the box? (#1246)

A real Hermes loads LCM-X. No setting of LCM-X is changed. Within two made-up weeks one person

- fills a chat until it is compacted, and lets the agent read a large file in it;
- comes back after a restart, starts another chat (/new), changes a decision there, and goes back (/resume);
- comes back after a second restart, in a third chat, and asks;
- goes on in the first chat on another day, branches it (/branch) and talks there until the branch is compacted too;
- asks in the branch, some days later, what was said on that day.

The chats share the gateway's name for the place where the person writes, as they do with /new, /resume and /branch --here.

Every line of ``STEPS`` is one test. A question counts as answered when LCM-X's tool hands over the right message: no model
judges. What is made up, and why, stands at the top of ``one_install_probe.py``. Of the days of a chat only the day of the
branch is asked for; weeks and months are not.

``KNOWN`` names the steps that do not work yet, with their issue and how the fault looks. It may only get shorter: a step
that begins to work turns red until its line is taken out, and so does a step that fails in another way than the known
one.
"""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

import pytest

from tests import one_install_probe as life
from tests.test_real_host_bypass_cooldown_wire import _hermes_python

_REPO = Path(__file__).resolve().parents[1]
DAYS = {"first": 1_794_301_200, "second": 1_794_560_400, "last": 1_794_819_600,  # 10, 13 and 16 November 2026, 09:00 UTC
        "branch": 1_795_078_800, "after": 1_795_338_000}  # the 19th and the 22nd

TIME = 600  # seconds for all days together: the job of real-host.yml has 30 minutes, for everything
REPEAT = """To repeat this run (another Hermes: see bench/instruments/reliability/hosts.ci.json):
H=$(mktemp -d); pip install uv==0.11.26 pytest numpy
python -m bench.instruments.reliability.ci prep --host upstream-v1.0.7 --root "$H" --out "$H/hosts.json"
export LCM_REAL_HERMES_PYTHON="$H/upstream-v1.0.7/venv/bin/python" LCM_REAL_HERMES_SRC="$H/upstream-v1.0.7/src"
PYTHONPATH="$PWD:$LCM_REAL_HERMES_SRC" python -m pytest tests/test_real_host_one_install.py -q -s -rA"""

# Older single messages that are copied into a branch are told as that day's talk too. The first step does not look at them
# (branch_dates does, for one answer): a repair of the copied summaries alone turns it green.
KNOWN = {  # step: what is known about it, how the fault looks, what the log says about it
    "branch_day_is_its_own": ("#3809, a named limit of v0.35.0: the day of a branch also tells what the copied summaries tell",
                              lambda week: set("EF") <= set(_told(week)) and bool(set(_told(week)) & set("ABD"))
                              and "C" not in _told(week) and not _own_turns_missing(week),
                              lambda week: f"told for the 19th: {_told(week)}, copied: {week['branch']['copied']}, "
                                           f"the summary of that day was ready: {week['after']['day ready']}, "
                                           f"{_what_is_missing(week)}"),
    "branch_dates": ("#3809, a named limit of v0.35.0: a copied answer shows the day of the branch as `stored`",
                     lambda week: set(_plumber_days(week)) == {(life.LAST, "2026-11-16"), (life.SIDE, "2026-11-19")} and not any(
                         hit.get("event_time") for hit in _plumber(week) if hit.get("session_id") == life.SIDE),
                     lambda week: f"days of the plumber: {_plumber_days(week)}, "
                                  f"sent at: {[hit.get('event_time') for hit in _plumber(week)]}"),
    "decision_new_before_old": ("#3951: the search prefers the chat that was closed last here, so an old decision in it stands "
                                "above the newer one from another chat; both are shown, each with its day",
                                lambda week: decision_new_value(week) and not decision_new_before_old(week) and decision_dates(week),
                                lambda week: "places of the decision: " + ", ".join(
                                    f"{which} {_place(week['last']['answers']['decision'], said)}"
                                    for which, said in (("new", life.NEW), ("old", life.OLD)))),
}
# May only go down. It rose from 1 to 3 when the two steps for a branched chat came in, and to 4 with the step for the order of
# two decisions: these were new steps for faults that were there before, not new faults. It fell to 3 when the search by meaning
# began to answer from the part of its index that is ready (#1956). The order of the decisions has no simple repair: with "the
# newer one first", a later message that only mentions the old value stands above the correction.
MOST_KNOWN = 3


class Week(dict[str, Any]):
    """The days that were played. A step that needs one that is missing says which day broke off."""
    broke_off = ""

    def __missing__(self, day: str) -> Any:
        raise AssertionError(f"this step needs the day {day!r}, but {self.broke_off}\n{REPEAT}")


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


def _own_turns_missing(week: dict[str, Any]) -> int:
    """How many turns of the branch's own talk are lost in the answer for its day. That answer tells the turns that were
    summarised, from the first one on, says how many messages it leaves out, and names the call that loads them: those are not
    lost. A turn that is named behind a gap was only the person's newest message when the summary was written: its messages are
    left out, too, and counted. Without a count, because LCM-X had no time to look, all that is not told counts as lost."""
    answer = week["after"]["answers"]["branch day"]
    left_out = sum((section.get("uncovered") or {}).get("count", 0) for section in answer.get("sections") or [])
    told, own = json.dumps(answer), week["branch"]["said"]["F"]
    summarised = next((number for number in range(own) if life.talk("F", number)[0][:5] not in told), own)
    return max(0, own - summarised - left_out // 2)


def _what_is_missing(week: dict[str, Any]) -> str:
    """For whoever reads a red run: a loss, or only an answer that had no time to count."""
    sections = week["after"]["answers"]["branch day"].get("sections") or []
    if any("count" not in section["uncovered"] for section in sections if section.get("uncovered") is not None):
        return "the answer gives no count of what it leaves out (no time to look?), so a lost turn can't be told from one left out"
    return f"turns of the branch neither told nor counted as left out: {_own_turns_missing(week)}"


def _plumber(week: dict[str, Any]) -> list[dict[str, Any]]:
    """The answer stands in the third chat and as a copy in its branch."""
    return [hit for hit in _hits(week["after"]["answers"]["plumber"]) if life.PLUMBER in _shown(hit)]


def _plumber_days(week: dict[str, Any]) -> list[tuple[str, str]]:
    """For each hit the chat and the day that it gives."""
    return [(str(hit.get("session_id")), _day(hit)) for hit in _plumber(week)]


def every_turn_is_answered(week: dict[str, Any]) -> bool:
    """No turn is refused because the chat no longer fits the window of the model, and the messages of no request to the chat model
    were larger than that window: the made-up one answers every size. The descriptions of the tools are not counted."""
    return all(week[day]["answered"] and not week[day]["refused"] and 0 < week[day]["largest"] <= life.WINDOW for day in DAYS)


def compacted(week: dict[str, Any]) -> bool:
    """Also the first chat after /new, /resume and two restarts, when other chats have used the same place (#1250). None fails
    on the way: there the summary was paid for and thrown away, turn after turn, until the old messages had left the list.
    A database that was locked for a moment is no such failure if the next compactions of that chat do the work."""
    tried = [(day, chat, status, str(reason)) for day in DAYS for chat, status, reason, *_ in week[day]["compactions"]]
    done = {(day, chat) for day, chat, status, _ in tried if status == "compacted"}
    return {("first", life.CHAT), ("second", life.OTHER), ("branch", life.CHAT), ("branch", life.BRANCH)} <= done and all(
        "SQLite lock" in reason and any(later[1:3] == (chat, "compacted") for later in tried[number + 1:])
        for number, (_, chat, status, reason) in enumerate(tried) if status == "error")


KEY = "Where does the spare key hang?"


def _said() -> dict[str, list[tuple[str, str]]]:
    """All that was said on the first two days, for each chat in its order: by whom, and the words."""
    turns = {life.CHAT: [(text, "All right.") for text in (life.FIRST, life.OLD, life.VET)],
             life.OTHER: [("Good morning, a new subject.", "All right."), (life.NEW, "All right.")]}
    turns[life.CHAT].append(("Please read the list of the valves.", "Done."))
    for chat, tag, number in life.SMALL_TALK:
        turns[chat] += [life.talk(tag, n) for n in range(number)]
    turns[life.CHAT].append((KEY, "Done."))
    return {chat: [line for turn in said for line in zip(("user", "assistant"), turn)] for chat, said in turns.items()}


def stored_once(week: dict[str, Any]) -> bool:
    """Every line of the first two days is stored once, as the words of the one who said it, in its order and under the chat in
    which it was said, and nothing else stands between. The answer that the agent gave again and again stands behind each of its
    questions. Looked at on the third day, whose own chat repeats two of the lines. Not looked at: tool calls and their results."""
    said = _said()
    rows = [(chat, role, text) for chat, role, text in week["last"]["rows"] if role in ("user", "assistant") and text]
    elsewhere = {text for chat, _, text in rows if chat not in said} - {KEY, "Done."}
    return not elsewhere & {text for lines in said.values() for _, text in lines} and said == {
        chat: [(role, text) for where, role, text in rows if where == chat] for chat in said}


def new_chat_is_empty(week: dict[str, Any]) -> bool:
    """No message of the old chat, no turn of it that a summary names, and no summary at all."""
    new_chat = week["second"]["new_chat"]
    return life.talk_in(new_chat) == "" and not any(text in new_chat for text in (life.FIRST, life.talk("A", 0)[1], life.SUMMARY))


def goes_on_where_it_was(week: dict[str, Any]) -> bool:
    """Back in the old chat its last messages stand in the prompt, behind the summary of the older ones."""
    back = week["second"]["back"]
    return life.talk("B", 1)[0] in back and "Recent Summary" in back and life.NEW not in back and "C" not in life.talk_in(back)


def said_before_the_compaction(week: dict[str, Any]) -> bool:
    return life.FIRST not in week["second"]["back"] and _place(week["second"]["answers"]["before"], life.FIRST) is not None


def fact_by_its_words(week: dict[str, Any]) -> bool:
    """The search by words itself has to find it: the one by meaning would find this message, too."""
    return any(life.FIRST in _shown(hit) and "fts" in hit.get("arms", ()) for hit in _hits(week["last"]["answers"]["words"]))


def _not_by_words(week: dict[str, Any]) -> bool:
    """The search by words ran, and it does not find the fact. One that broke off would prove nothing."""
    answer = week["last"]["answers"]["meaning by words"]
    return "results" in answer and not any("error" in key for key in answer) and _place(answer, life.VET) is None


def fact_in_other_words(week: dict[str, Any]) -> bool:
    return _place(week["last"]["answers"]["meaning"], life.VET) is not None and _not_by_words(week)


def fact_in_other_words_later(week: dict[str, Any]) -> bool:
    """The same question, asked again once every message is read for the search by meaning."""
    answers = week["last"]["answers"]
    found = _place(answers.get("meaning later"), life.VET) is not None
    assert found or week["last"]["vectors"], f"the background did not read every message in 120 s: this says nothing about the search\n{REPEAT}"
    return found and _not_by_words(week)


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


def branch_keeps_the_older_talk(week: dict[str, Any]) -> bool:
    """The older talk came into the branch only through the copied summaries, and it is still in the list after the branch's
    own compaction (#3809, repaired on main)."""
    day = week["branch"]
    return "A" in day["copied"]["summaries"] and day["copied"]["messages"] == "E" and "A" in day["knows"]


def branch_day_is_its_own(week: dict[str, Any]) -> bool:
    """Asked for the day of the branch, LCM-X tells of that day only, and no turn of the branch is lost in the answer. A branch
    that has lost the older talk proves nothing."""
    return branch_keeps_the_older_talk(week) and _told(week) == "EF" and not _own_turns_missing(week)


def branch_dates(week: dict[str, Any]) -> bool:
    """An answer that was copied into a branch keeps its day. "On Tuesday" is another Tuesday three days later."""
    return (life.LAST, "2026-11-16") in _plumber_days(week) and {day for _, day in _plumber_days(week)} == {"2026-11-16"}


def _not_as_said(week: dict[str, Any]) -> list[str]:
    """Turns of the day of the branch that aren't stored once in the chat in which they were said, or stand in another one.
    Only those turns of the first chat that Hermes copied may stand once more, in its branch."""
    rows = Counter((chat, content) for chat, role, content in week["after"]["rows"] if role in ("user", "assistant"))
    wrong = []
    for tag, chat in (("E", life.CHAT), ("F", life.BRANCH)):
        for number in range(week["branch"]["said"][tag]):
            for text in life.talk(tag, number):
                found = {where: count for (where, said), count in rows.items() if said == text}
                may_be_in = {chat, life.BRANCH} if text[:5] in week["branch"]["copied"]["turns"] else {chat}
                if chat not in found or not found.keys() <= may_be_in or set(found.values()) != {1}:
                    wrong.append(f"{text[:5]} {found}")
    return wrong


def branch_talk_stays_in_the_branch(week: dict[str, Any]) -> bool:
    """What is said in the branch is stored there, once, and not in the first chat, though both have the same place at the
    gateway. What was said in the first chat on that day is stored there once. Looked at on the last day."""
    return all(week["branch"]["said"].values()) and not _not_as_said(week)


STEPS = {  # and the answers that a step looks at
    every_turn_is_answered: (), compacted: (), stored_once: (), new_chat_is_empty: (), goes_on_where_it_was: (),
    said_before_the_compaction: ("before",), fact_by_its_words: ("words",),
    fact_in_other_words: ("meaning", "meaning by words"), fact_in_other_words_later: ("meaning later", "meaning by words"),
    decision_new_value: ("decision",), decision_new_before_old: ("decision",), decision_dates: ("decision",),
    saved_output_found: ("output",), saved_output_opened: ("output", "output opened"),
    branch_keeps_the_older_talk: (), branch_talk_stays_in_the_branch: (), branch_day_is_its_own: ("branch day",),
    branch_dates: ("plumber",),
}


@pytest.fixture(scope="module")
def week(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    if not os.environ.get("LCM_REAL_HERMES_PYTHON"):  # an explicit opt-in, as real-host.yml sets it
        pytest.skip("set LCM_REAL_HERMES_PYTHON to a real Hermes runtime")
    host = _hermes_python()
    assert host is not None
    root = tmp_path_factory.mktemp("one-install")
    days, until = Week(), time.monotonic() + TIME
    for day, at in DAYS.items():  # each day is a process of its own: a restart lies between them
        try:
            days[day] = _live(*host, root, day, at, until)
        except (AssertionError, subprocess.TimeoutExpired) as broken:  # the steps of the days before are still judged
            days.broke_off = f"the day {day!r} broke off: {str(broken)[-6_000:]}"
            break
    print(_what_happened(root, days), days.broke_off)
    return days


def _live(python: str, source: str | None, root: Path, day: str, at: float, until: float) -> dict[str, Any]:
    home, out = root / "hermes-home", root / f"{day}.json"
    if not home.exists():
        # A folder of its own, as Hermes installs a plugin, and compiled once: on a slow machine the first start would else
        # take longer than the 10 seconds after which Hermes goes on without the plugin.
        plugin = home / "plugins" / "hermes-lcm-x"
        shutil.copytree(_REPO, plugin, ignore_dangling_symlinks=True, ignore=shutil.ignore_patterns(
            ".*", "tests", "bench", "docs", "scripts", "candidate-runs", "venv", "*.db*", "__pycache__"))
        subprocess.run([python, "-m", "compileall", "-q", str(plugin)], capture_output=True, check=False,
                       timeout=max(1.0, until - time.monotonic()))
    run = subprocess.run(
        [python, str(_REPO / "tests/one_install_probe.py"), day, str(at), str(out)], cwd=source or None,
        capture_output=True, text=True, timeout=max(1.0, until - time.monotonic()), check=False,
        env={"HOME": str(root), "PATH": "/usr/bin:/bin", "HERMES_HOME": str(home), "TMPDIR": str(root), "TZ": "UTC",
             "HERMES_DISABLE_LAZY_INSTALLS": "1", "FASTEMBED_CACHE_PATH": str(root / "no-models"),
             "PYTHONDONTWRITEBYTECODE": "1"})
    assert run.returncode == 0, f"{run.stdout[-2_000:]}{run.stderr[-4_000:]}"
    return json.loads(out.read_text(encoding="utf-8"))


def _what_happened(root: Path, days: dict[str, Any]) -> str:
    """For whoever reads a red run: turns, refusals, compactions and what LCM-X and Hermes logged about them."""
    file = root / "hermes-home" / "compaction.log"
    log = file.read_text(encoding="utf-8").splitlines() if file.exists() else []
    lines = ["(chat, status, reason, turns answered, messages and tokens before, messages and tokens after)"]
    for day, found in days.items():
        lines += [f"{day}: {found['answered']} turns answered, {len(found['refused'])} refused {found['refused'][:3]}, "
                  f"largest request {found['largest']} tokens"]
        lines += [f"  {key}: {found[key]}" for key in ("copied", "knows", "said", "day ready") if key in found]
        lines += [f"  {compaction}" for compaction in found["compactions"][:40]]
    return "\n".join([*lines, "LOG", *(line[:400] for line in log[:120])])


@pytest.mark.parametrize("step", STEPS, ids=lambda step: step.__name__)
def test_step(week: dict[str, Any], step: Any) -> None:
    works, name = step(week), step.__name__
    answers = {key: answer for day in week.values() for key, answer in day.get("answers", {}).items()}
    seen = [f"{key}: {json.dumps(answers.get(key), ensure_ascii=False)[:7_000]}" for key in STEPS[step]]
    seen += [f"{day}: vectors ready {found.get('vectors')}, compactions {found['compactions'][-4:]}" for day, found in week.items()]
    seen += [f"{day}: a compaction failed: {tried}" for day, found in week.items() for tried in found["compactions"] if tried[1] == "error"]
    seen += [f"{day}: {key} {found[key]}" for day, found in week.items() for key in ("copied", "knows", "said") if key in found]
    if step is branch_talk_stays_in_the_branch and not works:
        seen.insert(0, f"not stored as said: {_not_as_said(week)[:8]}")
    seen += [REPEAT]
    if name in KNOWN:
        issue, fault, tell = KNOWN[name]
        seen.insert(0, told := tell(week))
        assert not works, (f"{name} works now. Was that the aim of this change? Then take it out of KNOWN and lower MOST_KNOWN. If not, "
                           f"something else has changed the answer, such as a search page in the wrong order; {told}\n{REPEAT}")
        assert fault(week), "\n".join([f"{name} fails, but not as known ({issue})", *seen])
        pytest.xfail(f"{issue}; {told}")
    assert works, "\n".join([f"{name}: {step.__doc__ or ''}", *seen])


def test_the_list_of_known_faults_only_gets_shorter() -> None:
    assert len(KNOWN) == MOST_KNOWN
    assert {*KNOWN} <= {step.__name__ for step in STEPS}


@pytest.mark.parametrize("step", STEPS, ids=lambda step: step.__name__)
def test_a_week_without_answers_passes_no_step(step: Any) -> None:
    """A tool that hands over nothing, or a wrong message, must never count as an answer."""
    wrong = {"hits": [{"snippet": "Something else was said.", "event_time": "2026-11-13T09:00:00Z"}]}
    answers = {name: wrong for names in STEPS.values() for name in names}
    full = life.talk("A", 40)[0] + life.FIRST
    days = {"answered": 0, "refused": [], "largest": 1, "compactions": [], "answers": answers, "rows": [], "new_chat": full, "back": full,
            "vectors": True, "copied": {"summaries": "", "messages": "", "turns": []}, "knows": "", "said": {"E": 1, "F": 1}}
    assert not step(dict.fromkeys(DAYS, days))


def test_the_branch_steps_tell_right_from_wrong() -> None:
    """Without a Hermes: each step is green for the right answer, and its known fault is seen only in the wrong one. A branch
    that has lost the older talk, an answer of which only the copy is left, a day without the branch's own talk or with a turn
    of it lost, an original that has taken the day of its copy and a copy that says it was sent on the day of the branch are
    neither repaired nor the known fault."""
    def week(told: str, *days: str, older: str = "ABDE", chats: tuple[str, ...] = (life.LAST, life.SIDE),
             key: str = "stored", said: int = 1, left_out: int = 0) -> dict[str, Any]:
        hits = [{"snippet": f">>>{life.PLUMBER[:3]}<<<{life.PLUMBER[3:]}", "session_id": chat, key: day}
                for chat, day in zip(chats, days)]
        day = {"content": told, "uncovered": {"count": left_out} if left_out else None}
        return {"branch": {"copied": {"summaries": older, "messages": "E"}, "knows": older + "F", "said": {"E": 4, "F": said}},
                "after": {"answers": {"branch day": {"sections": [day]}, "plumber": {"hits": hits}}}}

    right, wrong = week("[E03] [F00]", "2026-11-16", "2026-11-16"), week("[A07] [E03] [F00]", "2026-11-16", "2026-11-19")
    lost, new = week("[E03] [F00]", "2026-11-19", older="", chats=(life.SIDE,)), week("[A07] [E03]", "2026-11-19", "2026-11-16")
    assert not branch_day_is_its_own(week("[E03]"))
    fault = KNOWN["branch_day_is_its_own"][1]
    for left_out, whole in ((0, False), (1, False), (2, True)):  # the second turn of the branch: question and answer
        assert branch_day_is_its_own(week("[E03] [F00]", said=2, left_out=left_out)) is whole
        assert fault(week("[A07] [E03] [F00]", said=2, left_out=left_out)) is whole
    for left_out, whole in ((25, True), (23, False), (0, False)):  # as in the played weeks: of 13 turns the first is summarised,
        # the last one was the newest message then, and 25 messages are left out: the first answer and all of the other turns
        assert branch_day_is_its_own(week("[E03] [F00] [F12]", said=13, left_out=left_out)) is whole
        assert fault(week("[A07] [E03] [F00] [F12]", said=13, left_out=left_out)) is whole
    lost_turn, no_count = week("[E03] [F00] [F12]", said=13, left_out=23), week("[E03] [F00] [F12]", said=13, left_out=25)
    del no_count["after"]["answers"]["branch day"]["sections"][0]["uncovered"]["count"]
    assert "left out: 1" in _what_is_missing(lost_turn) and "no count" in _what_is_missing(no_count)
    assert not branch_day_is_its_own(no_count) and not fault(no_count)
    stamped = week("[E03] [F00]", "2026-11-16", "2026-11-19", key="event_time")
    assert not branch_dates(stamped) and not KNOWN["branch_dates"][1](stamped)
    assert branch_keeps_the_older_talk(right) and branch_keeps_the_older_talk(wrong) and not branch_keeps_the_older_talk(lost)
    for step in (branch_day_is_its_own, branch_dates):
        fault = KNOWN[step.__name__][1]
        assert step(right) and not fault(right) and not step(wrong) and fault(wrong)
        assert not step(lost) and not fault(lost) and not step(new) and not fault(new)


def test_talk_of_the_branch_in_another_chat_is_seen() -> None:
    """Without a Hermes: the last turns of the first chat may stand in the branch, too. No turn of the branch may stand in the
    first chat, none may be missing, and none may be there twice."""
    first, branch = ([[chat, "user", text] for n in range(2) for text in life.talk(tag, n)]
                     for tag, chat in (("E", life.CHAT), ("F", life.BRANCH)))
    copy = [[life.BRANCH, "user", first[-1][2]]]

    def right(*rows: list[str]) -> bool:
        return branch_talk_stays_in_the_branch({"branch": {"said": {"E": 2, "F": 2}, "copied": {"turns": ["[E01]"]}},
                                                "after": {"rows": [*rows]}})

    assert right(*first, *branch) and right(*first, *copy, *branch)
    for wrong in ([*first, *copy, *branch, [life.CHAT, "user", branch[0][2]]], [*first, *branch[1:]], [*first, *branch, branch[0]],
                  [*first[1:], *branch], [*first, *copy, *copy, *branch], [*first, *branch, [life.LAST, "user", first[0][2]]],
                  [*first, [life.BRANCH, "user", first[0][2]], *branch]):  # the last one: a turn that Hermes didn't copy
        assert not right(*wrong)


def test_the_order_of_two_decisions_is_known_only_with_both_and_their_days() -> None:
    """Without a Hermes: a lost newer decision, or one under a wrong day, is not the known fault."""
    def week(*said: tuple[str, str]) -> dict[str, Any]:
        return {"last": {"answers": {"decision": {"hits": [{"snippet": text, "event_time": day} for text, day in said]}}}}

    old, new, step = (life.OLD, "2026-11-10T09:00:00Z"), (life.NEW, "2026-11-13T09:00:00Z"), decision_new_before_old
    fault = KNOWN[step.__name__][1]
    assert step(week(new, old)) and not fault(week(new, old))
    assert not step(week(old, new)) and fault(week(old, new))
    for wrong in (week(old), week((life.OLD, new[1]), new), week(old, (life.NEW, old[1]))):
        assert not step(wrong) and not fault(wrong)


def test_a_changed_store_a_lock_and_a_missing_day_are_told_apart() -> None:
    """Without a Hermes: seen are one repeated answer stored twice while another is lost, the words of one side stored as the
    other's, two whole turns in the wrong order, a turn in another chat, one that stands in the third chat, too, a stray word and
    a piece of an answer. A database that was locked for a moment is no failed compaction if a later one of that chat does the
    work. A known fault of the third day is judged when the fourth broke off."""
    rows = [[chat, role, text] for chat, lines in _said().items() for role, text in lines]
    other = [[life.CHAT, "assistant", ""], [life.CHAT, "assistant", None], [life.CHAT, "tool", life.FIRST],
             [life.LAST, "user", KEY], [life.LAST, "assistant", "Done."], [life.LAST, "user", "Open it there, please."]]

    def right(*rows: list[str]) -> bool:
        return stored_once({"last": {"rows": [*rows]}})

    assert right(*rows) and right(*rows[:3], *other, *rows[3:])
    at, later = (next(n for n, row in enumerate(rows) if row[2] == life.talk("A", number)[0]) for number in (7, 9))
    for wrong in ([*rows[:at + 1], *rows[at + 2:later + 2], rows[later + 1], *rows[later + 2:]],
                  [*rows[:at], [life.CHAT, "assistant", rows[at][2]], *rows[at + 1:]],
                  [*rows[:at], *rows[at + 2:at + 4], *rows[at:at + 2], *rows[at + 4:]],
                  [*rows[:at], [life.OTHER, "user", rows[at][2]], *rows[at + 1:]], [*rows, rows[0]], rows[1:],
                  [*rows, [life.LAST, *rows[at][1:]]], [*rows[:at + 1], [life.CHAT, "assistant", "Done."], *rows[at + 1:]],
                  [*rows[:at + 1], [life.CHAT, "assistant", rows[at + 1][2][:300]], *rows[at + 1:]]):
        assert not right(*wrong)

    done, lock = [[chat, "compacted", ""] for chat in (life.CHAT, life.OTHER, life.BRANCH)], "summary publication blocked by SQLite lock"
    for failed, reason, harmless in ((0, lock, True), (3, lock, False), (0, "no contiguous source coverage", False)):
        day = {"compactions": [*done[:failed], [life.CHAT, "error", reason], *done[failed:]]}
        assert compacted({**dict.fromkeys(DAYS, {"compactions": done}), "after": day}) is harmless

    said = [{"snippet": text, "event_time": day} for text, day in ((life.OLD, "2026-11-10"), (life.NEW, "2026-11-13"))]
    days = Week(last={"answers": {"decision": {"hits": said}}, "compactions": []})
    with pytest.raises(pytest.xfail.Exception, match="places of the decision: new 1, old 0"):
        test_step(days, decision_new_before_old)


def test_a_search_that_broke_off_and_a_request_over_the_window_are_seen() -> None:
    """Without a Hermes: a search by words that broke off is no proof that only the one by meaning finds the fact."""
    found = {"hits": [{"snippet": life.VET}]}
    for by_words, right in (({"results": []}, True), ({"results": [{"snippet": life.VET}]}, False),
                            ({"error": "search failed"}, False), ({"message_search_error": "read_error", "results": []}, False),
                            ({"not json": "x"}, False)):
        week = {"last": {"answers": {"meaning": found, "meaning later": found, "meaning by words": by_words}, "vectors": True}}
        assert fact_in_other_words(week) is right and fact_in_other_words_later(week) is right
    for largest, right in ((life.WINDOW, True), (life.WINDOW + 1, False), (0, False)):
        assert every_turn_is_answered(dict.fromkeys(DAYS, {"answered": 1, "refused": [], "largest": largest})) is right


def test_a_day_that_broke_off_is_named() -> None:
    days = Week(first={"answered": 1, "refused": [], "largest": 1, "compactions": []})
    days.broke_off = "the day 'second' broke off: reason"
    for step in (every_turn_is_answered, compacted, new_chat_is_empty, branch_dates):
        with pytest.raises(AssertionError, match="the day 'second' broke off: reason"):
            step(days)
