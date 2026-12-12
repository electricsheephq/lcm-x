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


def content_identities(engine, incoming, stored):
    """Use the product digest on original input and actual stored payloads."""
    digest = import_module("hermes_lcm.ingest_ledger").identity_digest
    externalize = import_module("hermes_lcm.externalize")
    salt = engine._store.ingest_ledger_salt()
    stored_keys = {}
    unreadable = 0
    for store_id, row in stored.items():
        # Expand externalization only. A replay alias is not a content copy.
        content = engine._restore_ingest_payload_placeholders_in_content_identity(
            row["content"], session_id=row["session_id"],
        )
        if ref := externalize.extract_externalized_ref(content):
            payload = externalize.load_externalized_payload(
                ref, config=engine._config, hermes_home=engine._hermes_home,
            )
            if payload is None or not isinstance(payload.get("content"), str):
                unreadable += 1
                continue
            content = payload["content"]
        stored_keys[store_id] = digest(salt, row | {"content": content})
    return [digest(salt, row) for row in incoming], stored_keys, unreadable


def score(truth, writes, bindings, content_copies=(), incoming=None):
    rows = []
    for i, expected_id in enumerate(truth):
        stored_id, bound_id = writes.get(i), bindings.get(i)
        rows.append({"index": i, "expected": expected_id, "written": stored_id, "bound": bound_id,
                     "outcome": "new" if stored_id is not None else "bound" if bound_id is not None else "unstored"})
        if expected_id is None and stored_id is None:
            rows[-1]["B1_class"] = "OCCURRENCE-ONLY" if i in content_copies else "CONTENT-LEVEL"
            if i in content_copies:
                host = incoming[i] if incoming is not None else {}
                rows[-1]["B1_key"] = "KEYED" if any(host.get(k) is not None for k in ("timestamp", "message_uid")) else "UNKEYED"
    occurrence = sum(row.get("B1_class") == "OCCURRENCE-ONLY" for row in rows)
    keyed = sum(row.get("B1_key") == "KEYED" for row in rows)
    content = sum(row.get("B1_class") == "CONTENT-LEVEL" for row in rows)
    return {"B1": occurrence + content, "B1_occurrence_only": occurrence, "B1_content_level": content,
            "B1_occurrence_unkeyed": occurrence - keyed, "B1_occurrence_keyed": keyed,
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
