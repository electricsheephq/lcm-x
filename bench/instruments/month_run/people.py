"""The made-up people: where they live, how they write, which model sums up, who made their store, and what they say."""

import random
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

# In the far future: SQLite's own clock can't be moved, and the search ranks by age. So every age is 0, today and next year.
FIRST_DAY, DAYS = datetime(2031, 11, 1), 33  # to 3 December: November is over, and so are its days and weeks
RESTARTS = (10, 21)  # the days that begin with a restart; an older store changes to the tested tree at the first
OLDER_RELEASE = "v0.34.2"  # the last release whose stores take the older way to a week; later ones no longer do


@dataclass(frozen=True)
class Chat:
    """How somebody writes. ``fill``: the minutes of the day with a turn that holds no fact; ``new``: the minutes with a new chat."""

    words: int  # tokens of a message and of an answer; ``varied``: from a fifth of it to nearly twice as many
    fill: tuple = ()
    facts: int = 5  # a day; with one, its time moves from day to day
    steps: int = 0  # tool steps in a turn
    result: int = 0  # tokens of a tool's result
    new: tuple = ()
    varied: bool = True


FILL_TIMES = (480, 555, 630, 705, 840, 930, 1020, 1290)
CHATS = {
    "quiet": Chat(25, facts=1, varied=False),
    "normal": Chat(1500, FILL_TIMES),
    "busy": Chat(1500, FILL_TIMES, steps=8, result=3000),
    "several": Chat(1500, FILL_TIMES, new=(390, 705, 1175)),
}


@dataclass(frozen=True)
class Cell:
    zone: str
    chat: str
    model: str = "healthy"  # or "slow", "away", "slow and away"
    older: bool = False  # the last release made the store and played the days up to the first restart
    asks: bool = False  # a question about a day starts work on missing days; without it only the compactions do
    why: str = ""
    stretches: int = 3  # from a start to the next restart; with two the month ends after 21 days


CELLS = {
    "bangkok-slow": Cell("Asia/Bangkok", "normal", "slow", why="#3953: a slow model; #3280: the day in Bangkok"),
    "new-york-quiet": Cell("America/New_York", "quiet", asks=True, why="a chat that never needs a compaction gets no texts; #3280: New York's evening"),
    "utc-slow-older": Cell("UTC", "normal", "slow", older=True, why="#3863: months in a store of the last release; an update in the middle of a chat"),
    "bangkok-several": Cell("Asia/Bangkok", "several", why="#3864: facts of earlier chats are found; chats too short for a compaction get no texts"),
    "new-york-busy": Cell("America/New_York", "busy", "slow and away", stretches=2, why="tool steps, a compaction in the middle of a turn, and a night without the model"),
}


# ---- the models: how long an answer is and how long it takes
class Refused(Exception):
    """The provider says no (429)."""


def answer_tokens(kind, tokens, second_form):
    """Lengths as measured with a real model for summaries of a chat, of a day, and of a week or month."""
    if kind == "chat":
        return min(2000, max(110, 0.3 * tokens)) / (2 if second_form else 1)
    if second_form:
        return min(0.6 * tokens, 800 if kind == "day" else 1200)
    return min(1.05 * tokens, (1000 if kind == "day" else 1700) + 0.04 * tokens)


def answer_seconds(model, now, tokens, written, zone):
    if "away" in model:  # one night without a model: the tenth, from 20:00 to 08:00
        begin = FIRST_DAY.replace(tzinfo=ZoneInfo(zone)) + timedelta(days=9, hours=20)
        if 0 <= now - begin.timestamp() < 12 * 3600:
            raise Refused("Error code: 429 - usage limit reached")
    return tokens / 1000 + written / 25 if "slow" in model else 20  # slow: reads 1,000 tokens a second and writes 25


# ---- what they say
THINGS = ("locker code", "door code", "table number", "parking bay", "ticket number", "shelf number")
FACT = re.compile(rf"The (?:{'|'.join(THINGS)}) of [A-Z][a-z]+ is \d{{4}}\.")
FILLER = "The plumber came and the boiler was looked at again. "
SYLLABLES = [a + b for a in "bdfgklmnprstvz" for b in "aeiou"]


@dataclass(frozen=True)
class Fact:
    text: str
    name: str
    at: float
    day: object  # the person's own date


@dataclass(frozen=True)
class Turn:
    at: float
    sizes: tuple  # tokens of the person's message, of each tool step's two messages, and of the answer
    fact: Fact | None
    new: bool = False  # in a new chat


def padded(head, tokens):
    """``tokens`` tokens (4 characters each) that begin with ``head``."""
    size = max(0, int(tokens * 4) - len(head))
    return head + (FILLER * (size // len(FILLER) + 1))[:size]


# Minutes after the person's own midnight. The first and the last ones are where a day that isn't theirs goes wrong.
FACT_TIMES = (20, 390, 760, 1175, 1420)
ASK_TIMES = (40, 410, 780, 1195, 1430)


def turns(cell):
    """Every turn of the month, the same ones in each run."""
    luck, zone, found, names, chat = random.Random(f"{cell.chat} {cell.zone}"), ZoneInfo(cell.zone), [], set(), CHATS[cell.chat]

    def fact(when):
        while (name := "".join(luck.choices(SYLLABLES, k=4)).capitalize()) in names:
            pass
        names.add(name)
        return Fact(f"The {luck.choice(THINGS)} of {name} is {luck.randint(1000, 9999)}.", name, when.timestamp(), when.date())

    for day in range(DAYS):
        midnight = FIRST_DAY + timedelta(days=day)
        times = (FACT_TIMES[day * 3 % 5],) if chat.facts == 1 else sorted(FACT_TIMES + chat.fill)
        for minutes in times:
            when = (midnight + timedelta(minutes=minutes)).replace(tzinfo=zone)
            asked, answered = (int(chat.words * (luck.uniform(0.2, 1.8) if chat.varied else 1)) for _ in range(2))
            found.append(Turn(when.timestamp(), (asked, *[chat.result] * chat.steps, answered),
                              fact(when) if minutes in FACT_TIMES else None, minutes in chat.new))
    return found


def questions(cell):
    """When the person asks for a day: every third day at five times, two of them between midnight and 07:00."""
    zone = ZoneInfo(cell.zone)
    return [(FIRST_DAY + timedelta(days=day, minutes=minutes)).replace(tzinfo=zone).timestamp()
            for day in range(7, DAYS, 3) for minutes in ASK_TIMES]
