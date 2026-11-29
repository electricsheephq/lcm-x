"""Record source edges before the driver strips them from event receipts."""

import json


def append_nodes(run_dir, event, session_id, nodes):
    if not nodes:
        return
    with (run_dir / "lineage.jsonl").open("a", encoding="utf-8") as ledger:
        for node in nodes:
            record = {key: node[key] for key in ("node_id", "depth", "source_type", "token_count")}
            record.update(event=event, session_id=session_id, source_ids=json.loads(node["source_ids"] or "[]"))
            ledger.write(json.dumps(record) + "\n")
