"""Generated conversations for the proof of D3 and for the size run, written with the product's classes."""

import json
import time
from contextlib import ExitStack, closing
from unittest.mock import patch

BASE = 1_800_000_000.0
MAIN, SIDE = "conv-main", "conv-side"
# Words that exist only after T (or, for the unnamed file, only in a file no kept message names).
MARKERS = {
    "late_message": "zqlatemsgx", "batch_after_turn": "zqbatchx", "late_summary": "zqlatesumx",
    "late_source": "zqbacksumx", "late_child": "zqlatechildx", "late_file": "zqlatefilex",
    "unnamed_file": "zqunnamedfilex", "late_link": "zqlinkx", "late_session": "zqlatesessx",
    "clock_back": "zqclockx",
}
REPAIRED = "Repaired wording of the early ferry notes."


class Clock:
    """A frozen clock that moves only when told; payload names and every product stamp read it."""

    def __init__(self, start=BASE):
        self.now = start
        self._gmtime = time.gmtime

    def tick(self, step=1.0):
        self.now += step
        return self.now

    def __enter__(self):
        self._stack = ExitStack()
        for name, value in (("time", lambda: self.now), ("time_ns", lambda: int(self.now * 1e9)),
                            ("gmtime", lambda *args: self._gmtime(args[0] if args and args[0] is not None else self.now))):
            self._stack.enter_context(patch(f"time.{name}", value))
        return self

    def __exit__(self, *exc):
        self._stack.close()


def config(db, **extra):
    from hermes_lcm.config import LCMConfig

    return LCMConfig(database_path=str(db), embeddings_enabled=False, temporal_rollups_enabled=False,
                     large_output_externalization_enabled=True, large_output_externalization_threshold_chars=400,
                     summary_coverage_line=False, **extra)


class Writer:
    def __init__(self, db, home, clock, stack):
        from hermes_lcm.dag import SummaryDAG
        from hermes_lcm.store import MessageStore

        self.cfg, self.home, self.clock = config(db), str(home), clock
        self.store = stack.enter_context(closing(MessageStore(db, ingest_protection_config=self.cfg, hermes_home=self.home)))
        self.dag = stack.enter_context(closing(SummaryDAG(db)))

    def say(self, session, conversation, role, text, *, host_time=True, **fields):
        self.clock.tick()
        message = {"role": role, "content": text, **fields}
        if host_time:
            message["timestamp"] = self.clock.now - 0.5
        return self.store.append(session, message, conversation_id=conversation, source="chat")

    def tool(self, session, conversation, call_id, text):
        self.say(session, conversation, "assistant", "", tool_calls=[{
            "id": call_id, "type": "function", "function": {"name": "web_fetch", "arguments": "{}"}}])
        return self.say(session, conversation, "tool", text, tool_call_id=call_id, tool_name="web_fetch")

    def summarize(self, session, sources, text, *, depth=0, kind="messages", created_at=None, level=None):
        from hermes_lcm.dag import SummaryNode

        self.clock.tick()
        node = SummaryNode(session_id=session, depth=depth, summary=text, token_count=len(text.split()),
                           source_ids=list(sources), source_type=kind, created_at=created_at or self.clock.now)
        return self.dag.add_node(node, escalation_level=level, model="scripted" if level else "")

    def rotate(self, old, new):
        from hermes_lcm.db_bootstrap import rotation_predecessor_metadata_key

        self.clock.tick()
        self.dag.reassign_session_nodes(old, new)
        self.store.write_metadata_json([rotation_predecessor_metadata_key(new)], json.dumps(old), skip_unchanged=True)


def _repair(w):
    """The product's level 3 repair, with a scripted summary reply written from the node's own sources."""
    from hermes_lcm import escalation
    from hermes_lcm.engine import LCMEngine
    from hermes_lcm.level3_repair import repair_level3_fragments

    engine = LCMEngine(w.cfg, hermes_home=w.home)
    engine._store, engine._dag = w.store, w.dag
    engine._lifecycle = engine._assertions = engine._query_views = None
    engine._storage_ready = True
    with patch.object(escalation, "_call_llm_for_summary", side_effect=lambda *a, **k: REPAIRED):
        result = repair_level3_fragments(engine)
    if result["status"] != "ok" or [g["outcome"] for g in result["groups"]] != ["repaired"]:
        raise RuntimeError(f"fixture repair did not run: {result.get('reason')}")


def next_id(w):
    return w.store.connection.execute("SELECT seq FROM sqlite_sequence WHERE name = 'messages'").fetchone()[0] + 1


def conversation(db, home, *, stop=None):
    """One conversation handed over twice, with compactions on three levels, a repair after T, an interleaved
    session, saved tool results before and after T, a batch holding a turn, rows without a host time or with a
    blank conversation id, and links between messages. Two turns: "early" (before the first handover) and
    "batch" (inside a stored batch, after it).

    With ``stop`` (a turn's name) the run ends just before that turn (the replay stopped at T) and returns its id;
    otherwise it runs to the end and returns every turn, its store time and the named summaries."""
    from hermes_lcm import escalation
    from hermes_lcm.externalize import maybe_externalize_payload

    m = MARKERS
    ids, turns, times = {}, {}, {}
    with Clock() as clock, ExitStack() as stack:
        w = Writer(db, home, clock, stack)
        s1, side = [], []
        for i in range(12):
            role = "user" if i % 2 == 0 else "assistant"
            s1.append(w.say("s1", MAIN if i >= 6 else "", role,  # early rows: blank (legacy) conversation ids
                            f"Ferry note {i}: the boat to Lindholm leaves at {i + 7} o'clock.", host_time=i % 3 != 0))
            if i % 3 == 1:
                side.append(w.say("side", SIDE, role, f"Side thread {i}: the garden shed needs blue paint."))
        w.store.add_message_relations([[(s1[1], "reply_to", s1[0], 0, None)]])
        w.tool("s1", MAIN, "call-early", "Early harbour report bluefinch. " * 30)
        w.clock.tick()
        unnamed = maybe_externalize_payload(f"Unnamed scratch output {m['unnamed_file']}. " * 30, kind="raw_payload",
                                            role="assistant", session_id="s1", config=w.cfg, hermes_home=w.home,
                                            force=True)
        ids["l0a"] = w.summarize("s1", s1[0:4], "Ferry times from seven to ten.")
        ids["l0b"] = w.summarize("s1", s1[4:8], "Ferry times from eleven to fourteen.")
        ids["l1a"] = w.summarize("s1", [ids["l0a"], ids["l0b"]], "Ferry times, morning to afternoon.",
                                 depth=1, kind="nodes")
        if stop == "early":
            return {"turn": next_id(w), "nodes": dict(ids)}
        turns["early"] = w.say("s1", MAIN, "user", "Which ferry leaves first?")
        times["early"] = clock.now
        w.store.add_message_relations([[(s1[3], "reply_to", s1[2], 0, None)]])
        ids["fragment"] = w.summarize("s1", s1[8:10], "Ferry fifteen. " + escalation._L3_TRUNCATION_MARKER, level=3)
        ids["side"] = w.summarize("side", side, "Side thread about the shed.")
        w.store.record_session_lineage("side", "s1", source="fixture")
        w.rotate("s1", "s2")
        s2 = [w.say("s2", MAIN, "user" if i % 2 == 0 else "assistant",
                    f"Harbour note {i}: the pier closes at {i + 18} o'clock.", host_time=i != 2) for i in range(6)]
        w.say("side", SIDE, "user", "Side thread: the shed is painted.")
        ids["l0c"] = w.summarize("s2", s2[0:4], "Pier closing times.")
        ids["l1b"] = w.summarize("s2", [ids["l0c"]], "Pier times.", depth=1, kind="nodes")
        ids["l2"] = w.summarize("s2", [ids["l1a"], ids["l1b"]], "Ferry and pier times.", depth=2, kind="nodes")
        w.clock.tick()
        batch = [{"role": "assistant", "content": "Noted the pier times."},
                 {"role": "user", "content": "When does the last ferry to Lindholm leave?"},
                 {"role": "assistant", "content": f"It leaves at eighteen {m['batch_after_turn']}."}]
        rows = w.store.append_batch("s2", batch[:1] if stop else batch, conversation_id=MAIN, source="chat")
        if stop == "batch":
            return {"turn": rows[0] + 1, "nodes": dict(ids)}
        turns["batch"], times["batch"] = rows[1], clock.now
        t_time = clock.now
        late = [w.say("s2", MAIN, "user", f"Later the timetable changed {m['late_message']}."),
                w.say("side", SIDE, "assistant", f"Side later {m['late_message']}.", host_time=False)]
        w.summarize("s2", late[:1], f"Backdated summary {m['late_source']}.", created_at=t_time - 0.5)
        w.summarize("s2", s2[4:6], f"Late summary of early rows {m['late_summary']}.", level=2)
        w.summarize("s2", late[:1], f"Late summary of late rows {m['late_summary']}.")
        child = w.summarize("s2", s2[0:2], "Child summary of early rows.")
        w.summarize("s2", [child], f"Backdated parent {m['late_child']}.", depth=1, kind="nodes",
                    created_at=t_time - 0.25)
        w.summarize("s2", s2[0:2], f"Written after a clock set back {m['clock_back']}.", created_at=t_time - 0.1)
        w.clock.tick()
        _repair(w)
        w.tool("s2", MAIN, "call-late", f"Late harbour report {m['late_file']}. " * 30)
        w.say("s2", MAIN, "assistant", f"[Externalized payload: kind=raw_payload; ref={unnamed['path'].name}]")
        w.store.add_message_relations([[(late[0], "reply_to", s2[5], 0, None)]])
        w.clock.tick()
        w.store.record_session_lineage("s2", "side", source=m["late_link"])
        w.rotate("s2", m["late_session"])
        w.say(m["late_session"], MAIN, "user", "A new day on the ferry.")
    return {"turns": turns, "times": times, "nodes": ids}


def continued(db, home, *, stop=None):
    """A conversation id that goes on in a new session without a handover: the summary of the first session
    stays there."""
    m = MARKERS
    with Clock() as clock, ExitStack() as stack:
        w = Writer(db, home, clock, stack)
        first = [w.say("p", "chat-1", "user" if i % 2 == 0 else "assistant",
                       f"Garden note {i}: the beans go in row {i + 1}.") for i in range(6)]
        ids = {"p0": w.summarize("p", first[:4], "Bean rows one to four.")}
        second = [w.say("q", "chat-1", "user" if i % 2 == 0 else "assistant",
                        f"Garden note {i + 6}: water row {i + 1} at dawn.") for i in range(4)]
        ids["q0"] = w.summarize("q", second[:2], "Watering at dawn.")
        if stop:
            return {"turn": next_id(w), "nodes": dict(ids)}
        turn = w.say("q", "chat-1", "user", "Which row holds the beans?")
        t_time = clock.now
        late = w.say("q", "chat-1", "assistant", f"Row one {m['late_message']}.")
        w.summarize("q", [late], f"Late {m['late_summary']}.")
        w.summarize("p", first[4:6], f"Late summary of the first session {m['late_summary']}.")
    return {"turns": {"turn": turn}, "times": {"turn": t_time}, "nodes": ids}


def size_store(db, home, messages, moments=20, batch=50):
    """A large generated store for the size run: four interleaved sessions, leaf and condensed summaries,
    saved tool results and a rotation. Returns ``moments`` person turns spread over the store."""
    sessions = [("big-a", MAIN), ("big-b", SIDE), ("big-c", "conv-third"), ("big-d", "conv-fourth")]
    users, leaves, open_rows = [], {}, {}
    with Clock() as clock, ExitStack() as stack:
        w = Writer(db, home, clock, stack)
        for start in range(0, messages, batch):
            session, conversation = sessions[(start // batch) % len(sessions)]
            clock.tick()
            rows = [{"role": "user" if i % 2 == 0 else "assistant",
                     "content": f"Row {start + i} of {session}: item {(start + i) * 7919 % 100003} costs "
                                f"{(start + i) % 97} crowns at stall {(start + i) % 13}."}
                    for i in range(min(batch, messages - start))]
            if start % 3000 == 0:
                rows[-1] = {"role": "tool", "content": f"Inventory dump {start}. " * 40, "tool_call_id": f"call-{start}"}
            ids = w.store.append_batch(session, rows, conversation_id=conversation, source="chat")
            open_rows.setdefault(session, []).extend(ids)
            if len(open_rows[session]) >= 100:
                node = w.summarize(session, open_rows.pop(session), f"Stall prices of {session} up to row {start}.")
                leaves.setdefault(session, []).append(node)
                if len(leaves[session]) >= 10:
                    w.summarize(session, leaves.pop(session), f"Prices of {session}, ten blocks.", depth=1,
                                kind="nodes")
            if start <= messages // 2 < start + len(rows):
                w.rotate("big-a", "big-a2")
                sessions[0] = ("big-a2", MAIN)
            users.extend(store_id for store_id, row in zip(ids, rows) if row["role"] == "user")
    if moments > len(users):
        raise ValueError("not enough person turns for the requested moments")
    return [users[(i + 1) * len(users) // (moments + 1)] for i in range(moments)]
