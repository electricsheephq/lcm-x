"""Use committed input positions for writes and stored occurrences for replay truth."""

from importlib import import_module


def expected(case, first, cold, inserted, stored):
    """Resolve the script against the actual first-phase store."""
    for pos, store_id in inserted.items():
        host, row = first[pos], stored[store_id]
        assert (row["role"], row["observed_at"], row["tool_call_id"]) == (
            host["role"], host.get("timestamp"), host.get("tool_call_id")
        )
        assert row["tool_calls"] == host.get("tool_calls") or not (row["tool_calls"] or host.get("tool_calls"))
        content = import_module("hermes_lcm.message_content").normalize_content_value(host["content"])
        if row["content"] != content:
            ref = import_module("hermes_lcm.externalize").extract_externalized_ref(row["content"])
            assert host["role"] == "tool" and ref
    for source, host in zip(case.script, cold, strict=True):
        if source is not None:
            original = case.first[source]
            assert {k: v for k, v in host.items() if k not in ("content", "message_uid")} == {
                k: v for k, v in original.items() if k != "content"
            }
    return [inserted.get(source) for source in case.script]


def score(truth, writes, bindings):
    rows = []
    for i, expected_id in enumerate(truth):
        stored_id, bound_id = writes.get(i), bindings.get(i)
        rows.append({"index": i, "expected": expected_id, "written": stored_id, "bound": bound_id,
                     "outcome": "new" if stored_id is not None else "bound" if bound_id is not None else "unstored"})
    return {"B1": sum(row["expected"] is None and row["written"] is None for row in rows),
            "B2": sum(row["expected"] is not None and row["written"] is not None for row in rows),
            "wrong_bindings": [r["index"] for r in rows if r["bound"] is not None and r["bound"] != r["expected"]],
            "rows": rows}


def commit_probe(engine):
    """Return the input-index map from the transaction's committed callback only."""
    inserted = {}
    transaction = engine._ingest_messages_transaction

    def observe(messages, after_commit, *args, **kwargs):
        result = transaction(messages, after_commit, *args, **kwargs)
        after_commit.append(lambda: inserted.update(kwargs["prepared"].get("stored_at", {})))
        return result

    engine._ingest_messages_transaction = observe
    return inserted
