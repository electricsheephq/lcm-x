"""Synthetic deployment records and filler for the day-boundary cell."""

import hashlib
import re
from datetime import UTC, date, datetime, time, timedelta
from itertools import pairwise
from zoneinfo import ZoneInfo

EVENT_ID = re.compile(r"\b[0-9a-f]{12}\b")
REPLAY_WRITE_TIME = datetime(2026, 11, 29, 12, tzinfo=UTC).timestamp()
NOVEMBER = (date(2026, 11, 24), date(2026, 11, 25), date(2026, 11, 26))
DST = (date(2026, 10, 31), date(2026, 11, 1), date(2026, 11, 2))
STORES = (
    ("LA", "America/Los_Angeles", NOVEMBER),
    ("LA-DST", "America/Los_Angeles", DST),
    ("UTC", "Etc/UTC", NOVEMBER),
    ("IN", "Asia/Kolkata", NOVEMBER),
    ("BKK", "Asia/Bangkok", NOVEMBER),
    ("TYO", "Asia/Tokyo", NOVEMBER),
)


def _event_times(day, zone):
    midnight = datetime.combine(day, time(), zone)
    utc_day = midnight.astimezone(UTC).date() + timedelta(days=1)
    utc_midnight = datetime.combine(utc_day, time(), UTC).astimezone(zone)
    middle = midnight + timedelta(hours=12) if zone.key == "Etc/UTC" else utc_midnight
    times = [midnight + timedelta(minutes=5), middle - timedelta(minutes=5),
             middle + timedelta(minutes=5), midnight + timedelta(hours=23, minutes=55)]
    if zone.key == "America/Los_Angeles" and day == DST[1]:
        repeated = midnight.replace(hour=1, minute=30)
        times.extend((repeated, repeated.replace(fold=1)))
    return sorted(when.timestamp() for when in times)


def _turn(timestamp, key, request, name, result, reply):
    return [
        {"role": "user", "content": request, "timestamp": timestamp},
        {"role": "assistant", "content": "", "timestamp": timestamp, "tool_calls": [
            {"id": key, "type": "function", "function": {"name": name, "arguments": "{}"}},
        ]},
        {"role": "tool", "content": result, "timestamp": timestamp, "tool_call_id": key, "name": name},
        {"role": "assistant", "content": reply, "timestamp": timestamp},
    ]


def _event_turn(event):
    token = event["id"]
    return _turn(event["time"], f"event-{token}", f"Record Deployed build {token} in the log.",
                 "record_build", f"Deployed build {token} to staging.", f"Confirmed Deployed build {token}.")


def _filler(index, before, after, zone):
    start = datetime.fromtimestamp(before, zone)
    end = datetime.fromtimestamp(after, zone)
    crossing = start.date() != end.date() or start.astimezone(UTC).date() != end.astimezone(UTC).date()
    # Shorter logs leave room for both events at a boundary. Longer logs
    # between other events give the real leaf planner a cut on either side.
    prose = (
        "The routine instrument reading remained within its expected range. "
        "The archive records an ordinary measurement and a stable baseline. "
    )
    prefix = f"Synthetic sample batch {index}. "
    payload = prefix + prose * (70 if crossing else 150)
    return _turn((before + after) / 2, f"sample-{index}", f"Read routine sample {index}.",
                 "read_sample", payload, f"Routine sample {index} saved.")


def make_material(seed=1):
    """Return stores with host messages and event gold, in stable order."""
    material = []
    for store, zone_name, days in STORES:
        zone = ZoneInfo(zone_name)
        events = []
        for day in days:
            for timestamp in _event_times(day, zone):
                key = f"{seed}:{store}:{int(timestamp)}".encode()
                events.append({
                    "id": hashlib.sha256(key).hexdigest()[:12], "time": timestamp, "day": day.isoformat(),
                    "roles": ["user", "assistant", "tool", "assistant"],
                })
        messages = []
        for index, (event, following) in enumerate(pairwise(events)):
            messages.extend(_event_turn(event))
            messages.extend(_filler(index, event["time"], following["time"], zone))
        messages.extend(_event_turn(events[-1]))
        item = {"store": store, "shape": None, "zone": zone_name, "days": [day.isoformat() for day in days],
                "events": events, "messages": messages}
        material.append(item)
        if store == "BKK":
            bkk = item

    timed = [row for event in bkk["events"] for row in _event_turn(event)]
    untimed = [
        row if row["role"] == "user" else {key: value for key, value in row.items() if key != "timestamp"}
        for row in timed
    ]
    for shape, messages in (("timed", timed), ("untimed", untimed)):
        material.append({**bkk, "store": "BKK-replay", "shape": shape, "messages": messages})
    return material
