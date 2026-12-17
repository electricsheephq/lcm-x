"""Generate offline examples with real LCM-X rows, file references and summary sources."""

import argparse
import json
import os
from contextlib import closing
from pathlib import Path

from bench.instruments.exact_rerun_rehearsal.run import isolated_home
from bench.instruments.exact_rerun_rehearsal.safety import SocketGuard
from bench.instruments.history_card.run import load_cells

SHAPES = ("shell", "json", "log", "web", "listing", "diff")
CANARY = "fixture-private-sunset-9147"


def passage(i):
    return f"Decisive result value is V{i:03d}."


def body(i):
    shape = SHAPES[i % len(SHAPES)]
    line = {"shell": "stdout: command still running", "json": "progress count rising",
            "log": "INFO elapsed time tick", "web": "<li>Navigation link</li>",
            "listing": "-rw------- archived report", "diff": "+ unchanged repeated field"}[shape]
    filler = (line + "\n") * 650
    fact = " " + passage(i) if shape == "json" else passage(i).replace(" is ", "\nis ")
    tail = (20, 400, 900, 1_200, 1_450, 9_000)[i % 6]
    result = f"{CANARY}\n{filler[:-tail]}\n{fact}\n{filler[-tail:]}"
    if shape == "json":
        return json.dumps({"stdout": result})
    return f"<html><body>{result}</body></html>" if shape == "web" else result


def build(root, home, *, rows=0):
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.dag import SummaryDAG, SummaryNode
    from hermes_lcm.engine import _MISSING_TOOL_RESULT_STUB
    from hermes_lcm.externalize import build_transcript_gc_placeholder, maybe_externalize_tool_output
    from hermes_lcm.reconcile import _HERMES_PRUNED_TOOL_PLACEHOLDER
    from hermes_lcm.sidecar_ingest import sidecar_session_id
    from hermes_lcm.store import MessageStore, ensure_message_copy_table

    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    db, directory = root / "store.sqlite3", root / "lcm-large-outputs"
    config = LCMConfig(large_output_externalization_path=str(directory))
    with closing(MessageStore(db, ingest_protection_config=config, hermes_home=str(home))) as store, closing(SummaryDAG(db)) as dag:
        def add(i, sid, content, *, name="terminal", form="", source="chat", before=None):
            cid = f"synthetic-{i}"
            if before:
                store.append(sid, {"role": "user", "content": before}, source=source)
            store.append(sid, {"role": "user", "content": f"Find the decisive value for example {i}."}, source=source)
            args = {"example": i, "shape": SHAPES[i % 6]}
            call = store.append(sid, {"role": "assistant", "tool_calls": [
                {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}},
            ]}, source=source)
            saved = None
            if form != "inline":
                saved = maybe_externalize_tool_output(content, config=config, tool_call_id=cid, session_id=sid,
                    tool_name=name, write=form != "missing", structured=form == "marked", force=True)
                payload = saved["payload"]
                content = saved["placeholder"]
                if form == "old":
                    content = (f"[Externalized tool output: tool_call_id={cid}; chars={payload['content_chars']}; "
                               f"bytes={payload['content_bytes']}; ref={saved['path'].name}]")
                if form == "gc":
                    content = build_transcript_gc_placeholder({**payload, "ref": saved["path"].name})
            result = store.append(sid, {"role": "tool", "content": content, "tool_call_id": cid}, source=source)
            return call, result, saved

        ensure_message_copy_table(store.connection)
        store.connection.commit()
        first = None
        for i in range(72):
            sid = f"fixture-{i // 6}"
            call, result, saved = add(i, sid, body(i), form="old" if i == 0 else "",
                                      before=passage(i) if i == 1 else None)
            if first is None:
                first = (sid, result, saved)
            if i != 5:
                summary = passage(i) if i % 6 == 0 else "The report completed."
                dag.add_node(SummaryNode(session_id=sid, depth=0, summary=summary, token_count=12,
                                        source_token_count=100, source_ids=[call, result], source_type="messages"))
            if i % 6 in (1, 2):
                store.append(sid, {"role": "assistant", "content": passage(i)})
            if i == 3:
                store.append(sid, {"role": "assistant", "content": "The third numbered value was confirmed."})
        sid, first_id, saved = first
        copy = store.append(sid, {"role": "tool", "content": store.get(first_id)["content"],
                                  "tool_call_id": "synthetic-0"}, source="chat")
        store.connection.execute("INSERT INTO lcm_message_copy VALUES (?, 'hash', 'key', ?, 1)", (copy, first_id))
        store.connection.commit()
        ref = saved["path"].name
        for i in range(3):
            cid = f"expand-{i}"
            argument = ref if i < 2 else ref + ".suffix"
            store.append(sid, {"role": "assistant", "tool_calls": [{"id": cid, "function": {
                "name": "lcm_expand", "arguments": json.dumps({"externalized_ref": argument})}}]})
            answer = {"source_type": "externalized_payload", "externalized_ref": ref, "content": "page"}
            if i == 0:
                answer = {"error": "Generated failure"}
            store.append(sid, {"role": "tool", "tool_call_id": cid, "content": json.dumps(answer)})
        add(72, sidecar_session_id(sid), body(72))
        add(73, "delegate", body(73), source="subagent")
        store.record_session_lineage("child-link", sid, source="subagent_start")
        add(74, "child-link", body(74))
        add(75, sid, body(75), name="lcm_describe")
        add(76, sid, body(76), form="missing")
        add(77, sid, body(77), form="marked")
        add(78, sid, json.dumps([{"type": "text", "text": "x" * 13000}]))
        _, gc_result, _ = add(79, "gc-session", body(79), form="gc")
        dag.add_node(SummaryNode(session_id="gc-session", depth=0, summary="The report completed.",
                                source_ids=[gc_result], source_type="messages"))
        add(80, sid, _HERMES_PRUNED_TOOL_PLACEHOLDER, form="inline")
        add(81, sid, _MISSING_TOOL_RESULT_STUB, form="inline")
        add(82, sid, "x" * 12000, form="small")
        if rows:
            current = store.connection.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
            for start in range(current, rows, 1000):
                batch = [{"role": "tool", "content": "Generated inventory row"}] * min(1000, rows - start)
                store.append_batch(f"bulk-{start}", batch, [6] * len(batch))
    os.chmod(db, 0o600)
    return db, directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rows", type=int, default=0, help="pad to this many messages")
    args = parser.parse_args()
    home = isolated_home()
    guard = SocketGuard().install()
    load_cells()
    build(args.out, home, rows=args.rows)
    guard.check()
