"""Named counting rules and sensitivity readings for amendment 1."""

from dataclasses import dataclass, replace

HOUR = 3600
DAY = 24 * HOUR


@dataclass(frozen=True)
class Rule:
    share: int
    window: int = 3 * DAY
    floor: int = 5
    age: int = DAY
    ceiling: int = 200


JUDGED = {"strict": Rule(80), "wide": Rule(60)}
PROMPT = {f"{name}-prompt": name for name in JUDGED}
SIDES = {"original": Rule(0)}
for name, rule in JUDGED.items():
    SIDES.update({
        f"{name}-floor3": replace(rule, floor=3),
        f"{name}-age6h": replace(rule, age=6 * HOUR),
        f"{name}-age3d": replace(rule, age=3 * DAY),
        f"{name}-window7d": replace(rule, window=7 * DAY),
        f"{name}-limit50": replace(rule, ceiling=50),
        f"{name}-limit1000": replace(rule, ceiling=1000),
    })
RULES = JUDGED | SIDES
