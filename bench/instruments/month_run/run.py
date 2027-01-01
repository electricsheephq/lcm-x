"""One made-up month for each kind of user, through the real engine at default settings; see README.md.

python -B -m bench.instruments.month_run.run --work FOLDER [--tree FOLDER|COMMIT ...] [--cells NAME ...] [--jobs N] [--write]
Prints a table and compares it with recorded.json. Exit code: 0 as recorded, 1 something got worse, or better than recorded, 2 no valid run.
With several trees the first one is the measure for the others (that is the proof table), and only what got worse counts.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from io import BytesIO
from pathlib import Path

from bench.instruments.month_run import people

REPO = Path(__file__).resolve().parents[3]
RECORDED = Path(__file__).with_name("recorded.json")
MINUTES = 30  # for one stretch; far more than any takes
# Name of a number -> whether more is better, how much of a change says nothing (a share: of the whole; a count: of
# itself), and the feature it stands for. Measured in bangkok-slow and new-york-busy with another size of the summarised pieces, 23,000
# or 25,000 tokens instead of 24,000: "summary opened" moves by 0.105, the minutes by 0.12, "yesterday" and "in one step" by 0.033, other
# counts by 0.1 and other shares by 0.02 at most. Where a 0 stands nothing moved.
NUMBERS = {
    "lost": (False, 0, "storing each message"), "extra": (False, 0, "storing each message once"),
    "days": (True, 0, "text of a day"), "weeks": (True, 0, "text of a week"), "months": (True, 0, "text of a month"),
    "ready when asked": (True, 0.02, "texts in time"), "facts in days": (True, 0.02, "text of a day"), "facts in weeks": (True, 0.02, "text of a week"),
    "facts in months": (True, 0.02, "text of a month"), "requests": (False, 0.15, "the background worker"), "worker minutes": (False, 0.15, "the background worker"),
    "today": (True, 0.02, "lcm_recent"), "yesterday": (True, 0.04, "lcm_recent"), "a date": (True, 0.02, "lcm_recent"), "7 days": (True, 0.02, "lcm_recent"),
    "30 days": (True, 0.02, "lcm_recent"), "last week": (True, 0.02, "lcm_recent"), "last month": (True, 0.02, "lcm_recent"),
    "in one step": (True, 0.04, "lcm_recent"), "of another day": (False, 0.1, "lcm_recent"),
    "by words": (True, 0, "lcm_grep"), "answers by words": (True, 0, "lcm_grep"), "recalled": (True, 0.02, "lcm_recall"),
    "message opened": (True, 0, "lcm_expand after a search"), "chat opened": (True, 0, "lcm_load_session after a search"),
    "summary opened": (True, 0.12, "lcm_expand after a search"),
    "evidence": (True, 0, "lcm_expand_query"), "described": (True, 0, "lcm_describe"),
    "compactions": (False, 0.1, "compaction"), "prompt": (True, 0, "compaction"), "facts in the prompt": (True, 0.02, "compaction"),
    "section": (True, 0, "the section in the system prompt"), "same date": (True, 0, "the tools' date"), "errors": (False, 0, "the log"),
}


def unpack(tree, work):
    """A folder as it is; a commit as a plain copy in the work folder."""
    if Path(tree, "__init__.py").exists():
        return Path(tree).resolve()
    found = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--verify", f"{tree}^{{commit}}"], capture_output=True, text=True)
    if found.returncode:
        raise RuntimeError(f"{tree} is neither a folder with LCM-X nor a commit of this repository (a shallow clone has no tags)")
    folder = work / "trees" / found.stdout.strip()[:12]
    if not folder.exists():
        packed = subprocess.run(["git", "-C", str(REPO), "archive", found.stdout.strip()], capture_output=True, check=True).stdout
        folder.parent.mkdir(parents=True, exist_ok=True)
        half = Path(tempfile.mkdtemp(dir=folder.parent))
        with tarfile.open(fileobj=BytesIO(packed)) as tar:
            tar.extractall(half, filter="data")
        half.rename(folder)
    return folder


def play(name, tree, older, folder):
    """The whole month of one cell: one process from each start to the next restart."""
    cell, results = people.CELLS[name], []
    (folder / "home").mkdir(parents=True)
    env = {"PATH": os.environ["PATH"], "HOME": str(folder / "home"), "HERMES_HOME": str(folder / "home"), "TMPDIR": str(folder),
           "TZ": cell.zone, "LCM_RECALL_QUERY_TIMEOUT_S": "600",  # it counts real seconds, and a busy machine isn't what is played here
           "PYTHONPATH": str(REPO), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0"}
    for stretch in range(cell.stretches):
        used = older if cell.older and stretch == 0 else tree
        with open(folder / f"log-{stretch}.txt", "w") as log:
            code = subprocess.run([sys.executable, "-B", "-m", "bench.instruments.month_run.play", name, str(used), str(folder), str(stretch)],
                                  env=env, cwd=folder, stdout=log, stderr=log, timeout=MINUTES * 60).returncode
        written = folder / f"result-{stretch}.json"
        if code or not written.exists():
            raise RuntimeError(f"{name}, stretch {stretch}: no result (exit {code}), see {log.name}")
        results.append(json.loads(written.read_text()))
        if results[-1]["broken"]:
            raise RuntimeError(f"{name}: {results[-1]['broken'][0]}")
    return row(results)


def row(results):
    """The numbers of one cell: [reached, possible], or one number where there is no 'possible'."""
    last, used = results[-1], {}
    for result in results:
        for feature, days in result["used"].items():
            for day, numbers in days.items():
                used.setdefault(feature, {})[day] = [a + b for a, b in zip(used.get(feature, {}).get(day, [0, 0]), numbers)]

    def total(*features):
        return [sum(numbers[i] for feature in features for numbers in used.get(feature, {}).values()) for i in (0, 1)]

    errors = sum((Counter(result["errors"]) for result in results), Counter())
    asked = {name: total(f"lcm_recent: {name}") for name in ("today", "yesterday", "a date", "7 days", "30 days", "last week", "last month")}
    kinds = {"days": "day", "weeks": "week", "months": "month"}
    return {
        "lost": last["stored"]["lost"], "extra": last["stored"]["extra"], **{name: last["periods"][kind] for name, kind in kinds.items()},
        "ready when asked": [sum(result["on time"][i] for result in results) for i in (0, 1)],
        **{f"facts in {name}": last["facts"][kind] for name, kind in kinds.items()},
        "requests": sum(result["calls"].get("worker", 0) for result in results),
        "worker minutes": round(sum(result["busy"] for result in results) / 60), **asked,
        "in one step": [sum(result["at once"] for result in results), sum(asked[name][1] for name in ("today", "yesterday", "a date", "7 days"))],
        "of another day": sum(result["of another day"] for result in results),
        "by words": total("lcm_grep"), "answers by words": total("lcm_grep: an answer"), "recalled": total("lcm_recall"),
        "message opened": total("a message is opened"), "chat opened": total("a chat is opened"), "summary opened": total("a summary is opened"),
        "evidence": total("lcm_expand_query"), "described": total("lcm_describe"), "compactions": sum(result["compactions"] for result in results),
        "prompt": total("the prompt"), "facts in the prompt": total("facts in the prompt"),
        "section": total("section in the prompt"), "same date": total("the tools' date"),
        "errors": sum(errors.values()), "error lines": dict(errors), "used": used,
    }


def texts(numbers):
    return sum(numbers[name][0] for name in ("days", "weeks", "months") if name in numbers)


def changes(before, after):
    """-> the numbers that got worse, and those that got better.

    'Reached of possible' counts only when the share and what is missing both say so: with 31 of 32 after 32 of 33 a day
    less was possible, and one is missing as before. If far less was possible, the month used less of the feature: worse.
    A share that was nothing at all has to stay that.
    The worker's requests and minutes count only if they also changed for each text: more of them for more texts is no loss,
    more of them for no text at all is one. Facts of another day come with the texts: before the first text there is nothing to compare, and main() prints them.
    """
    worse, better = [], []
    written = [texts(before), texts(after)]
    for name, (more, slack, _) in NUMBERS.items():
        if name not in before:  # a new number that was never recorded
            worse.append(name)
            continue
        old, new = before[name], after[name]
        if isinstance(old, list):
            if old[1] - new[1] > max(1, old[1] / 10) or old[1] and not new[1]:
                worse.append(name)
                continue
            missing = (new[1] - new[0]) - (old[1] - old[0])
            old, new = (value[0] / (value[1] or 1) for value in (old, new))
            if old and new and ((new - old) * missing >= 0 or abs(new - old) <= slack):  # the first one ever, or the last one gone, always counts
                continue
            slack = 0
        elif name in ("requests", "worker minutes"):
            if not all(written):
                if written[1] or new <= old:
                    continue
                slack = 0
            else:
                each = [value / count for value, count in zip((old, new), written)]
                if (each[1] - each[0]) * (new - old) <= 0 or abs(each[1] - each[0]) <= slack * each[0]:
                    continue
        elif name == "of another day" and written[1] and not written[0]:
            continue
        if abs(new - old) > slack * abs(old) + 1e-9:
            (better if (new > old) == more else worse).append(name)
    return worse, better


def shown(value):
    return f"{value[0]}/{value[1]}" if isinstance(value, list) else str(value)


def table(trees, results, measure):
    """One line for each number, one column for each tree and cell; a number that got worse carries an exclamation mark."""
    columns = [(tree, name) for name in dict.fromkeys(name for _, name in results) for tree in trees]
    lines = [["", *(name for _, name in columns)], ["", *((Path(tree).name or tree)[:14] for tree, _ in columns)]]
    for number in NUMBERS:
        cells = []
        for tree, name in columns:
            before = measure(tree, name)
            bad = before and number in changes(before, results[tree, name])[0]
            cells.append(shown(results[tree, name][number]) + (" !" if bad else ""))
        lines.append([number, *cells])
    widths = [max(len(line[i]) for line in lines) for i in range(len(lines[0]))]
    return "\n".join("  ".join(text.ljust(width) for text, width in zip(line, widths)).rstrip() for line in lines)


def days(name, used):
    """Which feature the month used on which day: + it gave what it should, - in part, ! not at all, . not used."""
    dates = [people.FIRST_DAY.date() + timedelta(days=day) for day in range(people.DAYS)]
    lines = [f"{name:<24}" + "".join(str(date.day % 10) for date in dates)]
    for feature, noted in used.items():
        marks = ((noted.get(str(date)) or [0, 0]) for date in dates)
        lines.append(f"{feature:<24}" + "".join("." if not of else "+" if good == of else "-" if good else "!" for good, of in marks))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=Path, required=True, help="a folder for the stores; every run makes a new one in it")
    parser.add_argument("--tree", nargs="+", default=[str(REPO)])
    parser.add_argument("--older", default=people.OLDER_RELEASE, help="who makes the older stores: a folder or a commit")
    parser.add_argument("--cells", nargs="+", default=list(people.CELLS), choices=list(people.CELLS))
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--write", action="store_true", help="store the numbers of this run as the new measure")
    asked = parser.parse_args()
    plan = [(tree, name) for tree in asked.tree for name in asked.cells]
    try:
        asked.work.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="run-", dir=asked.work.resolve()))
        trees = {tree: unpack(tree, asked.work.resolve()) for tree in asked.tree}
        older = unpack(asked.older, asked.work.resolve()) if any(people.CELLS[name].older for name in asked.cells) else None
        with ThreadPoolExecutor(asked.jobs) as pool:
            results = dict(zip(plan, pool.map(lambda job: play(job[1], trees[job[0]], older, folder / f"{list(trees).index(job[0])}-{job[1]}"), plan)))
        (folder / "numbers.json").write_text(json.dumps([{"tree": tree, "cell": name, **numbers} for (tree, name), numbers in results.items()], indent=1))
        recorded = json.loads(RECORDED.read_text())["cells"] if RECORDED.exists() else {}
    except (RuntimeError, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"no valid run: {error}", file=sys.stderr)
        return 2
    first = asked.tree[0]

    def measure(tree, name):
        return results[first, name] if len(trees) > 1 else recorded.get(name)

    for names in [asked.cells] if len(trees) == 1 else [[name] for name in asked.cells]:  # several trees: a table for each cell
        print(table(list(trees), {(tree, name): results[tree, name] for tree in trees for name in names}, measure) + "\n")
    for name in asked.cells:
        print("\n" + days(name, results[first, name]["used"]))
    print(f"\nEverything of this run: {folder}")
    if asked.write:
        numbers = {name: {number: results[first, name][number] for number in NUMBERS} for name in asked.cells}
        gaps = json.loads(RECORDED.read_text())["known gaps"] if RECORDED.exists() else {}
        text = json.dumps({"known gaps": gaps, "cells": recorded | numbers}, indent=1)
        RECORDED.write_text(re.sub(r"\[\s+(\d+),\s+(\d+)\s+\]", r"[\1, \2]", text) + "\n")
        return 0
    other = [f"--tree {asked.tree[0]}"] * (asked.tree != [str(REPO)]) + [f"--older {asked.older}"] * (asked.older != people.OLDER_RELEASE)
    red, command = {}, " ".join(["python -B -m bench.instruments.month_run.run --work FOLDER", *other, "--cells"])
    for (tree, name), numbers in results.items():
        before = measure(tree, name)
        if before is None:
            print(f"{name}: no recorded numbers. Record them: {command} {name} --write")
            red[name] = True
            continue
        for word, some in zip(("WORSE", "BETTER"), changes(before, numbers)):
            for number in some:
                print(f"{word}: {name}, {number} ({NUMBERS[number][2]}): {shown(before.get(number, 'no record'))} -> {shown(numbers[number])}, tree {tree}")
            if some and (word == "WORSE" or len(trees) == 1):
                red[name] = True
        if texts(numbers) and not texts(before) and numbers["of another day"]:
            print(f"LOOK: {name}, the first texts: {numbers['of another day']} answers hold a fact of another day. Look at them before you record, tree {tree}")
        if numbers["error lines"]:
            print(f"{name}, the log: {numbers['error lines']}")
    if red and len(trees) == 1:
        print(f"""Again: {command} {' '.join(red)}
What a number means and which day it fell: the table above and {Path(__file__).with_name('README.md').relative_to(REPO)}.
If the change is meant to do this, record it, a gain too (or its loss later goes unseen): {command} {' '.join(red)} --write""")
    return int(bool(red))


if __name__ == "__main__":
    sys.exit(main())
