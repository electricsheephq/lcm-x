"""Capture the auxiliary-client boundary and replay the writer's unedited envelope on Linux."""

import base64
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import random
from time import monotonic
from types import SimpleNamespace
import zlib
from zoneinfo import ZoneInfo

import pytest

from hermes_lcm import escalation, rollup_periods, summary_stamps
from hermes_lcm.tokens import count_messages_tokens, count_tokens
from tests.harness import engine_context, pin_char_counter
from tests.test_summary_input_stamps import _stub_summary_provider, _summary_reply

RUN = Path(__file__).resolve().parents[1] / "candidate-runs/CX-DATES/real"
MAIN = dict(summary_prompt_version=1, summary_input_stamps=False, summary_coverage_line=False,
            summary_citation_dates=False, recall_summary_event_time=False)
ON = dict(summary_prompt_version=4, summary_input_stamps=True, summary_coverage_line=False,
          summary_citation_dates=True, recall_summary_event_time=True)
PROJECTS = ("book fair|ceramics market|sewing class|food drive|comedy night|puppet show|choir rehearsal|seed swap|"
            "craft auction|school play|print exhibition|language club|tool library|bicycle clinic|garden walk|art sale|"
            "poetry reading|photography course|repair cafe|dance recital|winter market|toy exchange|film club|chess meet")
AREAS = "entrance stage kitchen balcony courtyard lift gallery reception workshop studio".split()
ITEMS = "cables stools signs mats carts lights screens crates trays benches tables fans".split()


def project(i):
    rng = random.Random(3600 + i)
    zone = ZoneInfo("Asia/Bangkok" if i % 2 == 0 else "America/Los_Angeles")
    start = datetime(2025, 1, 2, 0 if i % 2 == 0 else 23, 12, tzinfo=zone) + timedelta(days=14*i)
    days = [start + timedelta(days=2*j) for j in range(20)]
    name = PROJECTS.split("|")[i]
    facts = []
    for field, pool, template, question in [
        ("lead", "Mira Tess Devin Pilar Ira Milo Della Owen Kim Uma Liv Ren Jo Arlo Ravi",
         "{v} is responsible for {k}.", "Who owns {k}? First name."),
        ("count", range(31, 180), "We ordered {v} {k}.", "How many {k} did we order?"),
        ("choice", "cedar bronze indigo amber cobalt birch emerald copper oak violet steel jade",
         "We settled on {v} for the {k}.", "Which finish did we choose for the {k}? One word."),
        ("task", "wash weigh label number sort sand pack recycle inspect reserve count replace",
         "Still pending: {v} the {k}.", "What remains to do to the {k}? One verb."),
    ]:
        keys = {"lead": "publicity catering permits transport accounts", "count": "badges tickets folders maps mugs",
                "choice": "desk rail backdrop frame arch", "task": "banners hinges costumes speakers curtains"}[field]
        for k, v in zip(keys.split(), rng.sample(pool.split() if isinstance(pool, str) else pool, 5)):
            facts.append((template.format(k=k, v=v), question.format(k=k), str(v)))
    rng.shuffle(facts)
    ix = sorted(rng.sample(range(1, 19), 8))
    events, answers = {}, []

    def event(n, text, day):
        events[ix[n]] = text
        answers.append(day.date().isoformat())

    event(0, "I signed the floor plan today.", days[ix[0]])
    event(1, "The deposit cleared yesterday.", days[ix[1]] - timedelta(days=1))
    permit = days[ix[2]] - timedelta(days=3)
    event(2, f"Permit granted on {permit:%Y-%m-%d}.", permit)
    event(3, "The rehearsal took place today.", days[ix[3]])
    events[ix[4]] = f"Tour booked for {start + timedelta(days=49):%Y-%m-%d}."
    events[ix[5]] = f"Delivery due on {start + timedelta(days=58):%Y-%m-%d}."
    moved = start + timedelta(days=rng.randrange(50, 56))
    event(6, f"Move the tour to {moved:%Y-%m-%d} instead. Confirmed.", moved)
    event(7, "The carrier has moved delivery to tomorrow.", days[ix[7]] + timedelta(days=1))
    questions = ["On what day was the floor plan signed?", "When did the deposit clear?", "When was the permit granted?",
                 "When did rehearsal happen?", "What is the final tour date?", "What is the final delivery date?"]
    view = [dict(role="system", content="Help plan local projects.")] if i % 4 < 2 else []
    for j, (fact, question, value) in enumerate(facts):
        questions.append(question)
        answers.append(value)
        area, item = rng.choice(AREAS), rng.choice(ITEMS)
        request = (f"For the {name}, check the {area} inventory before we change the layout. "
                   f"{fact} {events.get(j, '')} Can we still use the {item}?")
        readings = []
        for n in range(40):
            obj, place = rng.choice(ITEMS), rng.choice(AREAS)
            state = rng.choice(["ready for use", "needs a second check", "held for collection", "available in storage"])
            readings.append(f"Lot {j+1}/{n+1}: {rng.randint(2, 18)} {obj} by the {place}, {state}. "
                            f"Allow {rng.randint(10, 90)} cm for access. Return via the {rng.choice(AREAS)}.")
        tool_id = f"stock-{j}"
        view.extend([dict(role="user", content=request), dict(role="assistant", content="", tool_calls=[
            dict(id=tool_id, type="function", function=dict(name="inventory", arguments=json.dumps(dict(area=area))))]),
            dict(role="tool", tool_call_id=tool_id, content="\n".join(readings)),
            dict(role="assistant", content=f"I'll check the {item} in the {area} against the diagram, leave the "
                 f"{rng.choice(AREAS)} clear and ask the steward to confirm which lots can move. "
                 "Let's keep the aisle open while the crew checks the layout.")])
        for offset, row in enumerate(view[-4:]):
            row["timestamp"] = days[j].timestamp() + offset
    for j in range(12):
        ts = (days[-1] + timedelta(days=j+1)).timestamp()
        view.extend([dict(role="user", content=f"Check aisle {j}?", timestamp=ts),
                     dict(role="assistant", content=f"Aisle {j} clear.", timestamp=ts+1)])
    return zone, days[-1] + timedelta(days=13), view, questions, answers


def capture(home, monkeypatch, i, arm, settings, replay=None):
    zone, now, view, questions, answers = project(i)
    nonce = sha256(f"leaf-{i}".encode()).hexdigest()[:32]
    monkeypatch.setattr(escalation, "secrets", SimpleNamespace(token_hex=lambda size: nonce))
    monkeypatch.setattr(summary_stamps, "_summary_now", lambda: now)
    monkeypatch.setattr(rollup_periods, "host_zone", lambda config: (zone.key, "this machine"))
    calls = []

    def provider(*, messages, max_tokens, temperature, **kwargs):
        calls.append(dict(messages=messages, max_tokens=max_tokens, temperature=temperature))
        if replay:
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=replay))])
        return _summary_reply(nonce, "Project plans were discussed. (#2)\nExpand for details about: inventory")

    _stub_summary_provider(monkeypatch, provider)
    home.mkdir()
    with engine_context(home, window=64000, leaf_chunk_tokens=40000, embeddings_enabled=False, **settings) as e:
        e.ingest(view)
        conn = e._store.connection
        with conn:
            conn.execute("UPDATE messages SET timestamp=observed_at+86400 WHERE observed_at IS NOT NULL")
        rows = [r["content"] for r in view]

        def stored():
            return [r[0] for r in conn.execute("SELECT content FROM messages WHERE session_id='S' ORDER BY store_id")]

        assert stored() == rows
        before = monotonic()
        result = e.compress(view, current_tokens=e.threshold_tokens + 1)
        elapsed = round(1000 * (monotonic() - before), 2)
        nodes = e._dag.get_session_nodes("S")
        assert len(calls) == len(nodes) == 1, (i, arm, len(calls), len(nodes))
        node = nodes[0]
        request = calls[0]
        transcript = request["messages"][1]["content"]
        assert 20000 <= count_tokens(transcript) <= 40000, count_tokens(transcript)
        assert all(r["content"] in transcript for r in view[-104:-24]), (i, arm, len(node.source_ids))
        assert len(node.source_ids) == 80
        assert result and result[-2:] == view[-2:]
        assert any(node.summary in row["content"] for row in result)
        ids = [call["id"] for r in result for call in r.get("tool_calls", [])]
        assert ids == [r["tool_call_id"] for r in result if r["role"] == "tool"]
        rendered = e._render_summary_part(node, persist=True)
        e.ingest(deepcopy(result))
        assert stored() == rows
        costs = dict(reply=count_tokens(replay or ""), request=count_messages_tokens(request["messages"]), limit=request["max_tokens"],
                     visible=count_tokens(rendered), prompt=count_messages_tokens(result), calls=len(calls),
                     hidden=sum((Counter(rows) - Counter(r["content"] for r in result)).values()), ms=elapsed,
                     cut=80 - len(node.source_ids))
        return dict(case=i, arm=arm, zone=zone.key, questions=questions, answers=answers, request=request,
                    summary=rendered, costs=costs), result


def emit(data):
    print("LEAFDATA", base64.b64encode(zlib.compress(json.dumps(data).encode(), 9)).decode(), "LEAFEND")


@pytest.mark.parametrize("i", [0, 1, 2, 3])
def test_opt_in_and_default_send_and_return_the_same_text(tmp_path, monkeypatch, i):
    pin_char_counter(monkeypatch)
    explicit, left = capture(tmp_path / "explicit", monkeypatch, i, "on", ON)
    default, right = capture(tmp_path / "default", monkeypatch, i, "on", {})
    assert explicit["request"] == default["request"]
    assert left == right


def test_export_real_requests(tmp_path, monkeypatch, request):
    if request.config.getoption("capture") != "no":
        pytest.skip("use -s to export the reader experiment")
    pin_char_counter(monkeypatch)
    replies = RUN / "replies-1.jsonl"
    replay = {r["id"]: r["reply"] for r in map(json.loads, replies.read_text().splitlines())} if replies.exists() else {}
    for i in range(24):
        for arm, settings in [("main", MAIN), ("on", {})]:
            key = f"{i}-{arm}"
            row, _ = capture(tmp_path / key, monkeypatch, i, arm, settings, replay.get(key))
            emit(dict(row, id=key))
