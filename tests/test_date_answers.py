"""CX-DATES. Export only invented evidence, never answers from a model, on the Linux workers."""

import base64
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta
import json
import random
import re
import zlib
from time import monotonic
from zoneinfo import ZoneInfo

import pytest

from hermes_lcm import rollup_periods, summary_stamps, tools
from hermes_lcm.dag import SummaryNode
from tests.test_lcm_recall import MockProvider, _seed_summary_vectors
from hermes_lcm.tokens import count_messages_tokens, count_tokens
from tests.harness import engine_context, pin_char_counter
from tests.test_summary_input_stamps import _stub_summary_provider, _summary_reply


STAMP = dict(summary_input_stamps=True)
COVER = dict(summary_coverage_line=True)
CITE = dict(summary_citation_dates=True)
SPAN = dict(recall_summary_event_time=True)
DATED = dict(**STAMP, **COVER, **SPAN, summary_prompt_version=4)
ARMS = dict(main={}, stamps=STAMP, cover=COVER, cite=CITE, span=SPAN,
            pair={**STAMP, **COVER}, without=DATED, together={**DATED, **CITE})
PLACES = ("summary", "search", "both")
INSTRUCTION = (
    "Use no tools. Read only the supplied fictional log. Answer in {zone} local calendar days. "
    "Timestamped summary entries and citation days use {zone}. Literal booking dates are local. "
    "A range covers a whole summary. timestamp and stored indicate storage. "
    "A message date is when the statement was made, not necessarily when its subject happens. "
    "Return just a JSON array of six strings in order. Use ? for anything you cannot establish. "
    "Use YYYY-MM-DD for dates, whole days for intervals.\n"
)


def story(i, place):
    rng = random.Random(4800 + 100 * PLACES.index(place) + i)
    zone = ZoneInfo("Asia/Bangkok" if i % 4 in (0, 3) else "America/Los_Angeles")
    hour = (0 if zone.key == "Asia/Bangkok" else 23) if i % 3 != 1 else 12
    start = datetime(2024, 1, 1, hour, 25, tzinfo=zone) + timedelta(days=rng.randrange(560))
    end = start + timedelta(days=rng.randint(35, 59))
    days = [start + timedelta(days=d) for d in sorted(rng.sample(range(1, (end - start).days - 12), 7))]

    def iso(day):
        return day.date().isoformat()

    first, second = rng.sample(["amber", "indigo", "jade", "rose", "ivory", "cyan"], 2)
    old, new = rng.sample(range(21, 95), 2)
    a, b = rng.sample(range(2, 20), 2)
    events = [
        f"The {first} lamp broke today.",
        f"The {second} lamp broke today.",
        "I signed the lease today.",
        f"Capacity now {old}.",
        "Last Tuesday I found the spare key.",
        f"Capacity now {new}.",
        f"I moved the tour from {iso(end + timedelta(days=a))} to {iso(end + timedelta(days=b))}.",
    ]
    tuesday = days[4] - timedelta(days=(days[4].weekday() - 1) % 7 or 7)
    questions = [
        f"Which lamp broke first ({'/'.join(sorted([first, second]))})?",
        "What date did I sign the lease?",
        "How many days elapsed from signing to the tour rescheduling announcement?",
        "What is the latest capacity (number)?",
        "When was the spare key found (Tuesday strictly before that report)?",
        "What date is the tour now scheduled for?",
    ]
    truth = [first, iso(days[2]), str((days[6] - days[2]).days), str(new), iso(tuesday), iso(end + timedelta(days=b))]
    pairs = list(zip(days, events))
    # With both sources the earlier report and the update live on opposite sides, alternating which is newer.
    search = set() if place == "summary" else set(range(7))
    if place == "both":
        search = {0, 3, 4} if i % 2 else {1, 2, 5, 6}
    archived = [(day, "Kestrel " + fact) for j, (day, fact) in enumerate(pairs) if j in search]
    visible = [(day, fact) for j, (day, fact) in enumerate(pairs) if j not in search]
    if place == "both":
        visible.append((start, f"The tour is booked for {iso(end + timedelta(days=a))}."))
    return start, end, archived, sorted(visible), questions, truth


def transcript(start, end, visible, system):
    view = [{"role": "system", "content": "Keep a workshop log."}] if system else []
    pad = " The shelves were dusted and the small boxes sorted." * 45
    for j, (day, fact) in enumerate([(start, "Workshop opened."), *visible, (end - timedelta(days=12), "Log filed.")]):
        view.extend([dict(role="user", content=f"Log: {fact}", timestamp=day.timestamp()),
                     dict(role="assistant", content=f"Note {j}." + pad, timestamp=day.timestamp() + 1)])
    for j in range(12):
        ts = (end - timedelta(days=11 - j)).timestamp()
        view.extend([dict(role="user", content=f"Check shelf {j}?", timestamp=ts),
                     dict(role="assistant", content=f"Shelf {j} ok.", timestamp=ts + 3)])
    view[-1:-1] = [
        dict(role="assistant", content="", tool_calls=[dict(id="check", type="function",
             function=dict(name="shelf", arguments="{}"))], timestamp=ts + 1),
        dict(role="tool", content="Shelf intact.", tool_call_id="check", timestamp=ts + 2),
    ]
    return view


def extract(messages, keep_day):
    policy, data = (m["content"] for m in messages)
    lines = []
    for label, fact in re.findall(r"^\[([^\]]+)\]: Log: (.+)$", data, re.M):
        day = re.search(r"~?\d{4}-\d\d-\d\d \d\d:\d\d", label)
        source = re.search(r"#\d+", label)
        when = day[0] + " " if day and keep_day else ""
        cite = f" ({source[0]})" if source and "(#id)" in policy else ""
        lines.append(f"- {when}{fact}{cite}")
    return "\n".join(lines + ["Expand for details about: workshop log"])


def measure(tmp_path, monkeypatch, i, place, arm):
    start, end, archived, visible, questions, truth = story(i, place)
    monkeypatch.setattr(summary_stamps, "_summary_now", lambda: end)
    monkeypatch.setattr(rollup_periods, "host_zone", lambda config: (start.tzinfo.key, "this machine"))
    requests = []

    def provider(*, messages, **kwargs):
        requests.append(count_messages_tokens(messages))
        nonce = re.search(r'<lcm-summary nonce="([a-f0-9]+)">', messages[0]["content"])[1]
        return _summary_reply(nonce, extract(messages, i % 3 != 0))

    _stub_summary_provider(monkeypatch, provider)
    with engine_context(tmp_path, window=16000, conversation_id="workshop", **{**dict(summary_prompt_version=1,
                        summary_input_stamps=False, summary_coverage_line=False, summary_citation_dates=False,
                        recall_summary_event_time=False), **ARMS[arm]}) as e:
        ids = [e._store.append("previous", dict(role="user", content=text, timestamp=day.timestamp()))
               for day, text in archived]
        assert rollup_periods.engine_calendar(e).name == start.tzinfo.key
        view = transcript(start, end, visible, i % 2)
        e.ingest(view)
        # A late delivery on the next local date. Use wall time across DST.
        conn = e._store.connection
        observed = conn.execute("SELECT store_id, observed_at FROM messages WHERE observed_at IS NOT NULL").fetchall()
        late = [((datetime.fromtimestamp(t, start.tzinfo) + timedelta(days=1)).timestamp(), key)
                for key, t in observed]
        conn.executemany("UPDATE messages SET timestamp=? WHERE store_id=?", late)
        conn.commit()
        assert len(late) >= len(archived) + len(visible)
        rows = [r["content"] for r in view]

        def stored():
            return [r[0] for r in e._store.connection.execute(
                "SELECT content FROM messages WHERE session_id='S' ORDER BY store_id")]

        assert stored() == rows
        before = monotonic()
        result = e.compress(view, current_tokens=e.threshold_tokens + 1)
        elapsed = round(1000 * (monotonic() - before), 2)
        nodes = e._dag.get_session_nodes("S")
        assert result and len(nodes) == 1 and len(requests) == 1, (len(result), len(nodes), requests)
        node = nodes[0]
        body = node.summary
        assert all(text in body for _, text in visible), body
        assert any(body in r["content"] for r in result)
        assert [r["content"] for r in result[-4:]] == rows[-4:]
        assert result[-3]["tool_calls"][0]["id"] == result[-2]["tool_call_id"] == "check"
        rendered = e._render_summary_part(node, persist=True)
        e.ingest(deepcopy(result))
        assert stored() == rows
        assert e._store.connection.execute(
            "SELECT count(*) FROM messages WHERE session_id='previous'").fetchone()[0] == len(ids)
        assert e._render_summary_part(e._dag.get_node(node.node_id), persist=True) == rendered
        hits = []
        if archived:
            if i < 6:
                raw = json.loads(e.handle_tool_call("lcm_recall", {"query": "Kestrel"}))
            else:
                # A pre-existing index, not a new summary. Exercise default snippet delivery
                # with a semantic match and no literal overlap. Isolate time metadata from ranking.
                e._config.embedding_provider, e._config.embedding_model = "mock", "mock-model"
                width = 1 if i < 9 else 3
                vectors = []
                for j in range(0, len(ids), width):
                    text = " ".join(t for _, t in archived[j:j + width])
                    key = e._dag.add_node(SummaryNode(session_id="previous", depth=0, summary=text,
                                                     created_at=end.timestamp(), latest_at=end.timestamp(),
                                                     source_ids=ids[j:j + width], source_type="messages"))
                    vectors.append((key, [1.0, 0.0]))
                _seed_summary_vectors(e, vectors)
                monkeypatch.setattr(tools, "resolve_provider", lambda *_a, **_kw: MockProvider())
                raw = json.loads(e.handle_tool_call("lcm_recall", {"query": "aviary"}))
            hits = [{k: h[k] for k in ("kind", "snippet", "event_time", "event_time_start", "event_time_end",
                                      "stored", "timestamp", "store_id", "node_id") if k in h} for h in raw["hits"]]
            text = " ".join(h["snippet"].replace(">>>Kestrel<<<", "Kestrel") for h in hits)
            assert all(text.count(fact) == 1 for _, fact in archived), hits
            if i < 6:
                assert all("event_time" in h for h in hits)
            else:
                assert all(h["kind"] == "summary" for h in hits)
                assert all(("stored" in h) != e._config.recall_summary_event_time for h in hits)
                assert all(("event_time_start" in h) == e._config.recall_summary_event_time for h in hits)
        evidence = rendered + ("\nSearch hits:\n" + json.dumps(hits) if hits else "")
        prompt = INSTRUCTION.format(zone=start.tzinfo.key) + evidence + "\n" + "\n".join(questions)
        cost = dict(input=requests[0], summary=count_tokens(body), prompt=count_tokens(prompt),
                    host=count_messages_tokens(result), calls=len(requests), ms=elapsed,
                    hidden=sum((Counter(rows) - Counter(r["content"] for r in result)).values()))
        return dict(case=f"{place}-{i}", arm=arm, zone=start.tzinfo.key, midnight=start.hour != 12,
                    late=len(late), prompt=prompt, truth=truth, cost=cost)


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("batch", range(3))
def test_date_evidence_survives_compaction(tmp_path, monkeypatch, place, batch):
    pin_char_counter(monkeypatch)
    rows = []
    for i in range(batch * 4, batch * 4 + 4):
        for arm in ARMS:
            home = tmp_path / f"{i}-{arm}"
            home.mkdir()
            rows.append(measure(home, monkeypatch, i, place, arm))
    blob = base64.b64encode(zlib.compress(json.dumps(rows).encode(), 9)).decode()
    print("CXDATA", blob, "CXEND")
