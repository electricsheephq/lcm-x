"""Deterministic constructed conversations and their pre-build truth."""
from datetime import date, datetime, timedelta, timezone
from random import Random

START = date(2026, 11, 16)
DAYS = [START + timedelta(days=n) for n in range(21)]
WORKDAYS = [day for day in DAYS if day.weekday() < 5]


def periods(day):
    return [day.isoformat(), (day - timedelta(days=day.weekday())).isoformat(), day.replace(day=1).isoformat()]


def window(day, kind):
    if kind == "week":
        year, week, _ = day.isocalendar()
        return f"week:{year}-W{week:02d}"
    return f"month:{day:%Y-%m}"


def bounds(key):
    kind, start = key.split(":")
    if kind == "week":
        first = date.fromisoformat(start + "-1")
        return first, first + timedelta(days=6)
    first = date.fromisoformat(start + "-01")
    return first, (first.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)


TOPICS = ("review checklist", "fixture layout", "import worksheet", "handover outline", "archive index",
          "preview panel", "launch checklist", "layout notes", "export queue", "sample catalogue")
FILLER = (
    "Could we talk through the {topic} before we move on? I want the next draft to be easy to read. "
    "We should keep the wording consistent with the earlier discussion and leave room for feedback from the group.",
    "I looked over the {topic} and the general approach seems reasonable. We can start with a small example, "
    "then check the awkward cases separately. That should make it easier to explain the plan during our next meeting.",
    "For the {topic}, can we keep a clear distinction between provisional notes and the material that is ready to share? "
    "I'd prefer to discuss the formatting when the actual outline is settled, since it is easy to revise later.",
    "That makes sense for the {topic}. I'll organise the loose notes into a few sections and keep the open questions "
    "visible. We can revisit the order once we've had a chance to look at the examples together.",
    "One more thought about the {topic}: the explanation should be understandable to someone joining halfway through "
    "the project. The introductory paragraph can describe the purpose, with the supporting details in the appendix.",
    "Agreed. I'll keep the {topic} straightforward and check for inconsistent wording when we review the draft. "
    "The discussion can stay flexible while we're working, but the eventual reference should be easy to navigate.",
    "Could we walk through the {topic} from the viewpoint of a new collaborator? They will have the outline but little context. "
    "I'd like the decisions and unresolved questions to be visible without searching through the entire document.",
    "I'll review the {topic} for that scenario, including places where the outline refers to another section. "
    "Where a connection is important, I'll explain how the pieces relate and what a collaborator should look at first.",
    "For the {topic}, we should leave enough space to capture feedback. Can we distinguish suggestions about phrasing "
    "from questions that would actually change the proposed approach? Otherwise the review could become difficult to manage.",
    "The {topic} could use a short introduction and a separate area for feedback. I'll start with the purpose of the material, "
    "then arrange the details in the order someone would encounter them while working through the example.",
    "I'm wondering whether the {topic} needs the same amount of detail throughout. The worked example could deserve more room "
    "than the general background. Perhaps we can simplify the background and keep the discussion of the example intact.",
    "There are several ways to arrange the {topic}. I'll try moving the worked example near the explanation it illustrates "
    "and keep a small reference section at the end for questions that recur in the discussion.",
    "For the {topic}, let's think about what happens when someone reviews only a portion of the material. "
    "They ought to be able to identify the relevant assumptions and see which parts of the example depend on them.",
    "I'll look for places in the {topic} where a missing assumption might confuse a reader. "
    "A brief note near the relevant passage should be enough, especially if the fuller explanation appears elsewhere.",
    "Could we check whether the {topic} makes the sequence of tasks clear enough? Some of the notes describe things "
    "that can happen independently, so the outline should avoid implying that every step depends on the preceding one.",
    "In the {topic} I can describe the independent tasks separately, then bring them together at the point where "
    "the outcomes need to be compared. We can check that arrangement against the example during review.",
    "I'd like to keep the {topic} useful when the project changes slightly. We can describe the reasons for our choices "
    "and use examples for the details that might need updating. It should be possible to revise those details easily.",
    "That approach should work for the {topic}. I'll keep related notes together and use the explanatory sections "
    "to capture the reasons behind each choice. The examples can remain short enough to edit without much effort.",
    "Can we also check the terminology in the {topic}? The same description has been used in several different contexts. "
    "A reader should be able to tell from the surrounding material which meaning applies in a particular example.",
    "I'll compare the terms in the {topic} with the rest of the outline and adjust the examples where the intended meaning "
    "might be ambiguous. We can discuss whether a short glossary would help once the main sections are ready.",
    "For the {topic}, I want to leave a little room for someone to explain why an alternative came up. Even if the group "
    "chooses a different approach, that context might help the next person understand how the discussion developed.",
    "I'll put the alternatives for the {topic} near the relevant decisions, with a brief explanation of the circumstances "
    "that made each option worth considering. The discussion can then be read without reconstructing the entire review.",
    "Could we give the {topic} a more concrete example of the expected result? The general description is clear, "
    "but a practical illustration would help someone recognize when their own work matches what we had in mind.",
    "I'll prepare a small example for the {topic} covering the ordinary case and a situation where someone needs additional "
    "information. We can use both to check how well the explanation supports the decisions a reader has to make.",
)

FACT_TEXT = {
    "state": (
        "The assignment for {subject} is {value}{when}.",
        "Please use {value} for the {subject} assignment{when}.",
        "We're going with {value} for {subject}{when}.",
        "I've settled on {value} as the assignment for {subject}{when}.",
        "Put {value} in the assignment field for {subject}{when}.",
        "The choice for {subject} stands at {value}{when}.",
    ),
    "event": (
        "The event for {subject} is listed as {value}{when}.",
        "Under {subject}, the event reference is {value}{when}.",
        "Please note the {subject} event, listed under {value}{when}.",
        "The event entry for {subject} reads {value}{when}.",
        "For {subject}, use {value} as the event reference{when}.",
        "The event associated with {subject} has the reference {value}{when}.",
    ),
}


def generate(seed):
    rng = Random(seed)
    facts, messages, leaves, states = [], [], [], []
    subjects = rng.sample(range(10000, 99999), 60)
    values = rng.sample(range(100000, 999999), 60)
    # Six of the 24 initially assigned states receive a new value (one quarter).
    changes = {i: i - 6 for i in range(6, 12)}
    for i, day in enumerate(WORKDAYS):
        daily = []
        for slot in range(4):
            n = len(facts)
            kind = "state" if slot < 2 else "event"
            subject = f"{rng.choice(TOPICS)} {subjects[n]}"
            true = day
            if kind == "event":
                true = max(DAYS[0], min(DAYS[-1], day + timedelta(days=rng.choice((-1, 0, 1)))))
            if slot == 0 and i in changes:
                previous = states[changes[i]]
                previous["until"] = (day - timedelta(days=1)).isoformat()
                subject = previous["subject"]
            fact = dict(subject=subject, kind=kind, value=f"Varnholt-{values[n]}", said=day.isoformat(),
                        true=true.isoformat(), until=DAYS[-1].isoformat() if kind == "state" else None)
            if slot == 0:
                states.append(fact)
            facts.append(fact)
            relative = {-1: "yesterday", 0: "today", 1: "tomorrow"}[(true - day).days]
            when = "" if relative == "today" and rng.randrange(3) == 0 else f" {relative}"
            text = rng.choice(FACT_TEXT[kind]).format(subject=subject, value=fact["value"], when=when)
            daily.append(text)
        indexes = []
        for j in range(32):
            hour, minute = (8 + j // 3, (j % 3) * 20)
            if i in (0, 2) and j >= 30:
                hour, minute = 23, 35 + (j - 30) * 10
            if i in (1, 3) and j < 2:
                hour, minute = 0, 10 + j * 10
            stamp = datetime(day.year, day.month, day.day, hour, minute, tzinfo=timezone.utc)
            slots = (4, 12, 20, 30) if i in (0, 2) else (0, 8, 16, 24)
            text = daily[slots.index(j)] if j in slots else ""
            indexes.append(len(messages))
            messages.append(dict(role="user" if j % 2 == 0 else "assistant", content=text, time=stamp.isoformat()))
        if i in (1, 3):
            leaves[-1].extend(indexes[:2])
            indexes = indexes[2:]
        if i in (0, 14):
            leaves.extend([indexes[:10], indexes[10:20], indexes[20:]])
        else:
            middle = len(indexes) // 2
            leaves.extend([indexes[:middle], indexes[middle:]])
    # Size filler after laying out the midnight boundaries. Leave room for both token counters.
    for group in leaves:
        filler = [messages[i] for i in group if not messages[i]["content"]]
        target = 17_000 // len(filler)
        for msg in filler:
            templates = FILLER[int(msg["role"] == "assistant")::2]
            paragraphs = []
            for template in rng.sample(templates, len(templates)):
                paragraphs.append(template.format(topic=rng.choice(TOPICS)))
                if sum(map(len, paragraphs)) >= target:
                    break
            msg["content"] = "\n\n".join(paragraphs)
    merges = [list(range(n, n + 4)) for n in range(0, len(leaves) - 4, 4)]
    expected = {kind: sorted({periods(date.fromisoformat(msg["time"][:10]))[i] for msg in messages})
                for i, kind in enumerate(("day", "week", "month"))}
    positive, negative = [], []
    for n, fact in enumerate(facts):
        day = date.fromisoformat(fact["true"])
        kind = "week" if n % 2 else "month"
        key = window(day, kind)
        positive.append(question(fact, day, key, fact["value"]))
        start, end = bounds(key)
        if fact["kind"] == "state":
            # Before the first assignment of this subject, never between state versions.
            first = min(date.fromisoformat(f["true"]) for f in facts if f["subject"] == fact["subject"])
            other = first - timedelta(days=1)
        else:
            choices = [start + timedelta(days=n) for n in range((end - start).days + 1)]
            other = rng.choice([d for d in choices if d.isoformat() not in (fact["said"], fact["true"])])
        if start <= other <= end:
            negative.append(question(fact, other, key, "none"))
    changed = {f["subject"] for f in facts if sum(g["subject"] == f["subject"] for g in facts) > 1}
    mandatory = [q for q in positive if q["subject"] in changed]
    chosen = mandatory + rng.sample([q for q in positive if q not in mandatory], 40 - len(mandatory))
    # Deduplicate negative questions (a subject may have two states).
    negatives = list({(q["subject"], q["date"], q["window"]): q for q in negative}.values())
    chosen += rng.sample(negatives, 20)
    rng.shuffle(chosen)
    for n, q in enumerate(chosen):
        q["id"] = f"q{n + 1:02}"
    return dict(seed=seed, messages=messages, facts=facts, leaves=leaves, merges=merges,
                expected=expected, questions=chosen)


def question(fact, day, key, answer):
    what = "assignment" if fact["kind"] == "state" else "recorded event"
    start, end = bounds(key)
    return dict(subject=fact["subject"], date=day.isoformat(), window=key, answer=answer,
                said_outside=not start <= date.fromisoformat(fact["said"]) <= end,
                text=f"What was the {what} for the {fact['subject']} on {day.isoformat()}?")
