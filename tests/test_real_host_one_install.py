"""One install, one life: does everything work together the way LCM-X comes out of the box? (#1587)

A real Hermes loads LCM-X. No setting of LCM-X is changed. Within a made-up week one person

- fills a chat until it is compacted, and lets the agent read a large file in it;
- comes back after a restart, starts another chat (/new), changes a decision there, and goes back (/resume);
- comes back after a second restart, in a third chat, and asks.

Every line of ``STEPS`` is one test. A question counts as answered when LCM-X's tool hands over the right message: no model
judges. What is made up, and why, stands at the top of ``one_install_probe.py``. The days and months of a long chat are
not asked for here.

``KNOWN`` names the steps that do not work yet, with their issue. It may only get shorter: a step that begins to work
turns red until its line is taken out.
"""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import subprocess
from typing import Any

import pytest

from tests import one_install_probe as life
from tests.test_real_host_bypass_cooldown_wire import _hermes_python

_REPO = Path(__file__).resolve().parents[1]
DAYS = {"first": 1_794_301_200, "second": 1_794_560_400, "last": 1_794_819_600}  # 10, 13 and 16 November 2026, 09:00 UTC

KNOWN: dict[str, str] = {}
MOST_KNOWN = 0  # may only go down


def _hits(answer: Any) -> list[dict[str, Any]]:
    return [hit for key in ("hits", "results") for hit in (answer or {}).get(key) or []]


def _place(answer: Any, text: str) -> int | None:
    """Where the first hit stands that shows this text."""
    return next((n for n, hit in enumerate(_hits(answer)) if text in json.dumps(hit, ensure_ascii=False)), None)


def compacted(week: dict[str, Any]) -> bool:
    done = Counter(chat for day in week.values() for chat, status in day["compactions"] if status == "compacted")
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


def decision_new_value(week: dict[str, Any]) -> bool:
    return _place(week["last"]["answers"]["decision"], life.NEW) is not None


def decision_new_before_old(week: dict[str, Any]) -> bool:
    answer = week["last"]["answers"]["decision"]
    new, old = _place(answer, life.NEW), _place(answer, life.OLD)
    return new is not None and (old is None or new < old)


def decision_dates(week: dict[str, Any]) -> bool:
    """Whoever sees both values also sees which one is from when."""
    hits = _hits(week["last"]["answers"]["decision"])
    days = {text: str(hit.get("event_time") or hit.get("stored") or "")[:10]
            for text in (life.OLD, life.NEW) for hit in hits if text in json.dumps(hit)}
    return days.get(life.NEW) == "2026-11-13" and days.get(life.OLD, "2026-11-10") == "2026-11-10"


def saved_output_found(week: dict[str, Any]) -> bool:
    return any("7731" in json.dumps(hit) and hit.get("externalized_ref") for hit in _hits(week["last"]["answers"]["output"]))


def saved_output_line(week: dict[str, Any]) -> bool:
    answers = week["last"]["answers"]
    return life.VALVE in json.dumps([answers["output"], answers.get("output opened")])


STEPS = (
    compacted, stored_once, new_chat_is_empty, goes_on_where_it_was, said_before_the_compaction, fact_by_its_words,
    fact_in_other_words, decision_new_value, decision_new_before_old, decision_dates, saved_output_found, saved_output_line,
)


@pytest.fixture(scope="module")
def week(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    if not os.environ.get("LCM_REAL_HERMES_PYTHON"):  # an explicit opt-in, as real-host.yml sets it
        pytest.skip("set LCM_REAL_HERMES_PYTHON to a real Hermes runtime")
    host = _hermes_python()
    assert host is not None
    python, source = host
    root = tmp_path_factory.mktemp("one-install")
    home = root / "hermes-home"
    (home / "plugins").mkdir(parents=True)
    (home / "plugins" / "hermes-lcm-x").symlink_to(_REPO)
    days = {}
    for day, at in DAYS.items():  # each day is a process of its own: a restart lies between them
        out = root / f"{day}.json"
        run = subprocess.run(
            [python, "-B", str(_REPO / "tests/one_install_probe.py"), day, str(at), str(out)], cwd=source or None,
            capture_output=True, text=True, timeout=240, check=False,
            env={"HOME": str(root), "PATH": "/usr/bin:/bin", "HERMES_HOME": str(home), "TMPDIR": str(root), "TZ": "UTC",
                 "HERMES_DISABLE_LAZY_INSTALLS": "1", "FASTEMBED_CACHE_PATH": str(root / "no-models")})
        assert run.returncode == 0, f"the {day} day broke off: {run.stdout[-2_000:]}{run.stderr[-4_000:]}"
        days[day] = json.loads(out.read_text(encoding="utf-8"))
    return days


@pytest.mark.parametrize("step", STEPS, ids=lambda step: step.__name__)
def test_step(week: dict[str, Any], step: Any) -> None:
    works, name = step(week), step.__name__
    if name in KNOWN:
        assert not works, f"{name} works now: take it out of KNOWN and lower MOST_KNOWN"
        pytest.xfail(KNOWN[name])
    assert works, f"{name}: {json.dumps({day: found.get('answers') for day, found in week.items()}, ensure_ascii=False)[:6_000]}"


def test_the_list_of_known_faults_only_gets_shorter() -> None:
    assert len(KNOWN) == MOST_KNOWN and set(KNOWN) <= {step.__name__ for step in STEPS}


@pytest.mark.parametrize("step", STEPS, ids=lambda step: step.__name__)
def test_a_week_without_answers_passes_no_step(step: Any) -> None:
    """A tool that hands over nothing, or a wrong message, must never count as an answer."""
    wrong = {"hits": [{"snippet": "Something else was said.", "event_time": "2026-11-13T09:00:00Z"}]}
    answers = {name: wrong for name in ("before", "words", "meaning", "meaning by words", "decision", "output", "output opened")}
    full = life.talk("A", 40)[0] + life.FIRST
    days = {"compactions": [], "answers": answers, "rows": [], "new_chat": full, "back": full}
    assert not step({"first": days, "second": days, "last": days})
