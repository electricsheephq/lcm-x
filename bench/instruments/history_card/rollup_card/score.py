"""Pure scoring for the fixed day-rollup card bars."""
import calendar
import re
from collections import Counter
from datetime import date, timedelta
from fractions import Fraction
from statistics import mean, stdev

from .history import periods

NORMAL = str.maketrans({"‐": "-", "‑": "-", "−": "-", "\u00a0": " ", "\u202f": " ", "\u2009": " "})


def normalize(text):
    return text.translate(NORMAL)


MONTHS = {name.lower(): i for i in range(1, 13) for name in (calendar.month_name[i], calendar.month_abbr[i])}
MONTHS["sept"] = 9
MONTH = "(?:" + "|".join(name + (r"\.?" if len(name) <= 4 and name not in ("may", "june", "july") else "")
                         for name in sorted(MONTHS, key=len, reverse=True)) + ")"
DAY = r"\d{1,2}(?:st|nd|rd|th)?"
YEAR = r"(?:,?\s+\d{4})?"
ISO = r"\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-](?:\d{2}:\d{2}|\d{4}(?!-\d{2}-\d{2})))?)?"
DATE = rf"(?:{ISO}|{DAY}\s+{MONTH}{YEAR}|{MONTH}\s+{DAY}{YEAR})"
SEP = r"\s*(?:to\b|[-–—])\s*"
DATES = re.compile(rf"(?<!\w)(?:(?P<early>{DAY}){SEP}(?P<day_month>{DAY}\s+{MONTH}{YEAR})|"
                   rf"(?P<month_day>{MONTH}\s+{DAY}){SEP}(?P<late>{DAY}{YEAR})|"
                   rf"(?P<first>{DATE})(?:{SEP}(?P<last>{DATE}))?)(?!\w)", re.I)
RELATIVE = re.compile(r"\b(yesterday|today|tomorrow)\b", re.I)
WEEKDAY = re.compile(r"\b(" + "|".join(calendar.day_name) + r")\b", re.I)
WEEKDAYS = {name.lower(): i for i, name in enumerate(calendar.day_name)}
LIST = re.compile(r"^(\s*)(?:[-*•]|\d+[.)])\s+")


def parse_date(text, anchor):
    if re.fullmatch(ISO, text, re.I):
        return date.fromisoformat(text[:10])
    pieces = re.sub(r"(?<=\d)(?:st|nd|rd|th)\b", "", text.lower()).replace(".", "").replace(",", " ").split()
    month, day = (pieces[0], pieces[1]) if pieces[0] in MONTHS else (pieces[1], pieces[0])
    return date(int(pieces[2]) if len(pieces) > 2 else anchor.year, MONTHS[month], int(day))


def explicit(text, anchor):
    for match in DATES.finditer(text):
        try:
            if match["early"]:
                last = parse_date(match["day_month"], anchor)
                first = last.replace(day=int(re.match(r"\d+", match["early"])[0]))
            elif match["late"]:
                first = parse_date(match["month_day"], anchor)
                month = match["month_day"].split()[0]
                last = parse_date(month + " " + match["late"], anchor)
                first = first.replace(year=last.year)
            else:
                first = parse_date(match["first"], anchor)
                last = parse_date(match["last"], first) if match["last"] else first
                if match["last"] and last < first and last.month < first.month and not re.search(r"\d{4}", match["last"]):
                    last = last.replace(year=last.year + 1)
            yield match, (first, last)
        except ValueError:
            continue


def nearest(matches, hit):
    def distance(item):
        match = item[0]
        if match.end() <= hit.start():
            return hit.start() - match.end(), 0
        return max(0, match.start() - hit.end()), 1
    return min(matches, key=distance, default=(None, None))[1]


def value_matcher(values):
    canonical = {normalize(v).casefold(): v for v in values}
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, canonical)) + r")(?!\w)", re.I)
    return pattern, canonical


def heading_date(line, anchor, kind, value_pattern):
    clean = LIST.sub("", normalize(line)).strip().strip("#*[]() :.,!?")
    if value_pattern.search(clean):
        return None
    dates = list(explicit(clean, anchor))
    if len(dates) == 1:
        match, given = dates[0]
        label = WEEKDAY.sub("", clean[:match.start()] + clean[match.end():])
        if len(re.findall(r"\w+", label)) <= 4:
            return given
    if kind != "month" and WEEKDAY.fullmatch(clean):
        day = anchor + timedelta(days=WEEKDAYS[clean.lower()] - anchor.weekday())
        return day, day
    return None


def dating_units(text, anchor, kind, value_pattern):
    """Keep continued list items and wrapped prose together, with their indentation."""
    lines, indent = [], None
    for line in text.splitlines():
        heading = heading_date(line, anchor, kind, value_pattern)
        item = LIST.match(normalize(line))
        if lines and (heading or item or not line.strip() or (indent is not None and not line.startswith((" ", "\t")))):
            yield "\n".join(lines), indent, None
            lines, indent = [], None
        if heading:
            yield line, len(item[1].expandtabs()) if item else None, heading
        elif line.strip():
            if item:
                indent = len(item[1].expandtabs())
            lines.append(line)
    if lines:
        yield "\n".join(lines), indent, None


def sentences(unit, anchor):
    # Periods inside date expressions (including month abbreviations) stay intact.
    dates = [m.span() for m, _ in explicit(normalize(unit), anchor)]
    start = 0
    for match in re.finditer(r"[.!?]\s+", unit):
        if not any(a <= match.start() < b for a, b in dates):
            yield unit[start:match.start() + 1]
            start = match.end()
    yield unit[start:]


def dated_hits(text, values, kind, start):
    """Yield the date, rule and surrounding text for each occurrence."""
    if not values:
        return
    anchor = date.fromisoformat(start)
    pattern, canonical = value_matcher(values)
    heading, heading_text, parents = None, None, []
    for unit, indent, dated_heading in dating_units(text, anchor, kind, pattern):
        if indent is None:
            parents.clear()
        else:
            while parents and parents[-1][0] >= indent:
                parents.pop()
        if dated_heading:
            heading, heading_text = dated_heading, unit
            if indent is not None:
                parents.append((indent, heading, unit))
            continue
        inherited, context = (parents[-1][1:] if parents else (heading, heading_text))
        for item in [unit] if indent is not None else sentences(unit, anchor):
            matching = normalize(item)
            dates = list(explicit(matching, anchor))
            relative = [(m, anchor + timedelta(days={"yesterday": -1, "today": 0, "tomorrow": 1}[m[0].lower()]))
                        for m in RELATIVE.finditer(matching)]
            weekdays = [(m, anchor + timedelta(days=WEEKDAYS[m[0].lower()] - anchor.weekday()))
                        for m in WEEKDAY.finditer(matching)]
            for hit in pattern.finditer(matching):
                given, rule = nearest(dates, hit), 1
                if given is None and relative:
                    day = nearest(relative, hit) if kind == "day" else None
                    given, rule = ((day, day), 2) if day else (None, "undated")
                elif given is None and weekdays:
                    day = nearest(weekdays, hit) if kind != "month" else None
                    given, rule = ((day, day), 3) if day else (None, "undated")
                elif given is None:
                    given, rule = (inherited, 4) if inherited else ((anchor, anchor), 5) if kind == "day" else (None, "undated")
                yield canonical[hit[0].casefold()], given, rule, item, context
            if indent is not None:
                parent_dates = {d for _, d in dates}
                if not dates:
                    days = relative if relative and kind == "day" else weekdays if not relative and kind != "month" else []
                    parent_dates = {(d, d) for _, d in days}
                if len(parent_dates) == 1:
                    parents.append((indent, parent_dates.pop(), unit))


def dated_values(text, values, kind, start):
    """Return every distinct (value, date/range/None) in a rollup."""
    return {(value, given) for value, given, *_ in dated_hits(text, values, kind, start)}


def accepted(fact):
    days = {date.fromisoformat(fact[key]) for key in ("said", "true")}
    if fact["until"]:
        start, end = date.fromisoformat(fact["true"]), date.fromisoformat(fact["until"])
        days.update(start + timedelta(days=n) for n in range((end - start).days + 1))
    return days


def right_date(given, days):
    return given is not None and 0 <= (given[1] - given[0]).days < 7 and any(given[0] <= day <= given[1] for day in days)


def measure(manifest, arm, *, audit=None):
    facts = {f["value"]: f for f in manifest["facts"]}
    truth = {v: accepted(f) for v, f in facts.items()}
    false, empty_false = set(), set()
    eligible, kept, present, undated = Counter(), Counter(), Counter(), Counter()
    missing = []
    rows = {(row["kind"], row["start"]): row for row in arm["rollups"]}
    def pairs_for(row):
        hits = list(dated_hits(row["text"], facts, row["kind"], row["start"]))
        if audit is not None:
            audit.extend(dict(kind=row["kind"], period=row["start"], value=v,
                              date=[d.isoformat() for d in given] if given else None,
                              rule=rule, accepted=right_date(given, truth[v]), item=item, heading=heading)
                         for v, given, rule, item, heading in hits)
        return {(v, given) for v, given, *_ in hits}
    for kind, starts in manifest["expected"].items():
        # JSON may sort the keys, so derive the period index explicitly.
        i = ("day", "week", "month").index(kind)
        for start in starts:
            wanted = {v for v, f in facts.items() if periods(date.fromisoformat(f["said"]))[i] == start}
            eligible[kind] += len(wanted)
            row = rows[kind, start]
            if not row["ready"]:
                missing.append(row)
                continue
            pairs = pairs_for(row)
            correct = {v for v, given in pairs if right_date(given, truth[v])}
            kept[kind] += len(correct & wanted)
            present[kind] += len({v for v, _ in pairs} & wanted)
            undated[kind] += len({v for v, d in pairs if d is None} & wanted)
            if kind == "day":
                false.update((v, d) for v, d in pairs if d is not None and not right_date(d, truth[v]))
    empty_days = arm.get("empty_days", [])
    for row in empty_days:
        if row["ready"]:
            empty_false.update((v, d) for v, d in pairs_for(row)
                               if d is not None and not right_date(d, truth[v]))
    answers, outside = Counter(), Counter(right=0, wrong=0)
    valid_values = {normalize(v).casefold() for v in facts} | {"none"}
    for q in manifest["questions"]:
        expected = normalize(q["answer"]).casefold()
        reply = arm["answers"].get(q["id"])
        reply = normalize(reply).strip().casefold() if isinstance(reply, str) else None
        kind = "none" if expected == "none" else "answer"
        outcome = "invalid" if reply not in valid_values else "right" if reply == expected else "wrong"
        answers[f"{kind}_{outcome}"] += 1
        if q.get("said_outside"):
            outside["right" if outcome == "right" else "wrong"] += 1
    return dict(false=len(false), empty_false=len(empty_false), empty_ready=sum(row["ready"] for row in empty_days), eligible=dict(eligible), kept=dict(kept),
                present=dict(present), undated=dict(undated), missing=missing, expected=sum(map(len, manifest["expected"].values())),
                answers=dict(answers), said_outside=dict(outside), attempts=arm["attempts"])


def interval(deltas):
    average = mean(deltas)
    half = 1.8331 * stdev(deltas) / len(deltas) ** 0.5
    return [average - half, average + half]


def bars(pairs):
    if len(pairs) != 10:
        raise ValueError("ten finished histories required")
    off, on = zip(*pairs)
    false_off, false_on = sum(x["false"] for x in off), sum(x["false"] for x in on)
    improved = sum(a["false"] > b["false"] for a, b in pairs)
    answer = [(b["answers"].get("answer_right", 0) - a["answers"].get("answer_right", 0)) * 100 / 40 for a, b in pairs]
    none = [(b["answers"].get("none_right", 0) - a["answers"].get("none_right", 0)) * 100 / 20 for a, b in pairs]
    retention_deltas = {kind: [Fraction((b["kept"].get(kind, 0) - a["kept"].get(kind, 0)) * 100, a["eligible"][kind])
                               for a, b in pairs] for kind in ("day", "week", "month")}
    kept = {kind: mean(deltas) for kind, deltas in retention_deltas.items()}
    missing = [row for b in on for row in b["missing"]]
    expected = sum(b["expected"] for b in on)
    blocked = [r for r in missing if any(word in r["reason"].lower() for word in
               ("waiting", "unresolved day", "copied", "not ready", "rollup-wait")) or
               re.search(r"incomplete: (?:old-form )?(?:day|week) ", r["reason"], re.I)]
    attempts_off, attempts_on = sum(a["attempts"] for a in off), sum(b["attempts"] for b in on)
    gates = {"B1": 2 * false_on <= false_off and improved >= 8, "B2 answer": interval(answer)[0] > -5,
             "B2 none": mean(none) >= -5, "B3 week": kept["week"] >= -5, "B3 month": kept["month"] >= -5,
             "B4": 50 * len(missing) <= expected and not blocked, "B5": 2 * attempts_on <= 3 * attempts_off}
    misses = [key for key, passed in gates.items() if not passed]
    verdict = "INCONCLUSIVE" if false_off < 20 else "MISS" if misses else "PASS"
    return dict(verdict=verdict, missed=misses if verdict == "MISS" else [], gates=gates,
                false_off=false_off, false_on=false_on, improved=improved, answer_mean=mean(answer),
                answer_interval=interval(answer), none_mean=mean(none), none_interval=interval(none), kept={k: float(v) for k, v in kept.items()},
                deltas=dict(answer=answer, none=none, **{k: list(map(float, v)) for k, v in retention_deltas.items()}),
                missing=len(missing), expected=expected, blocked=blocked, attempts_off=attempts_off, attempts_on=attempts_on)


def pilot(check, off, on, readings):
    reached = {arm: {s["period_kind"] for read in rows for s in read["sections"] if s["kind"] == "rollup"}
               for arm, rows in readings.items()}
    gates = dict(frontier=check["frontier_merges"] >= 3, leaves=check["covered_leaves"] == check["merged_leaves"],
                 survival=check["leaf_facts"] > 0 and check["merged_facts"] > 0,
                 reader=all({"week", "month"} <= kinds for kinds in reached.values()), false_dates=off["false"] >= 3,
                 leaf_compression=10 * check["first_level"]["copies"] <= check["first_level"]["count"])
    return dict(verdict="PASS" if all(gates.values()) else "MISS", gates=gates, check=check,
                reader={arm: sorted(kinds) for arm, kinds in reached.items()}, false_off=off["false"])
