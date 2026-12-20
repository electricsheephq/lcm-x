"""Only verified generated summaries yield to the retained recovery anchor."""

from contextlib import closing
import sqlite3

import pytest

from hermes_lcm.engine import _OVERFLOW_RECOVERY_OVERCAP_NOTE, _OVERFLOW_RECOVERY_PLACEHOLDER
from hermes_lcm.tokens import count_message_tokens, count_messages_tokens
from tests.test_issue_3072_recovery_floor import make_engine  # noqa: F401
from tests.test_issue_3072_recovery_floor_r6 import _add_summary_part

_USER_BLOB = (
    "[Recent Summary (d0, node 1)]\nUSER-AUTHORED-BLOB: please compare this with my notes "
    + "detail " * 60 + "\n[Expand for details: my notes] and what about item [3]"
)


@pytest.mark.parametrize("storage", ["stored-with-provenance", "stored-without-provenance", "host-only"])
def test_compress_keeps_summary_shaped_user_turn(make_engine, monkeypatch, storage):  # noqa: F811
    engine = make_engine()
    system = {"role": "system", "content": "You are helpful."}
    older = {"role": "user", "content": "OLDER-REAL: migrate billing"}
    reply = {"role": "assistant", "content": "Sure."}
    newest = {"role": "user", "content": _USER_BLOB}
    messages = [system, older, reply, newest]

    assert engine._looks_like_active_summary_blob(_USER_BLOB)
    if storage == "host-only":
        engine.ingest(messages[:-1])
        monkeypatch.setattr(engine, "_ingest_messages", lambda messages, **kwargs: messages)
    else:
        engine.ingest(messages)
        with closing(sqlite3.connect(engine._config.database_path)) as connection, connection:
            provenance = ("real_user_scaffold_store_id:%",)
            assert connection.execute("SELECT count(*) FROM metadata WHERE key LIKE ?", provenance).fetchone() == (1,)
            if storage == "stored-without-provenance":
                assert connection.execute("DELETE FROM metadata WHERE key LIKE ?", provenance).rowcount == 1

    cap = count_messages_tokens([system, older]) + 6
    monkeypatch.setattr(type(engine), "_overflow_recovery_assembly_cap", lambda self, **kwargs: cap)
    recovery_calls = []
    assemble = engine._assemble_overflow_recovery_context

    def observe_recovery(*args, **kwargs):
        anchor = kwargs.get("retained_user_message")
        recovery_calls.append((anchor["content"] if anchor is not None else None, kwargs["preserve_latest_user"]))
        return assemble(*args, **kwargs)

    monkeypatch.setattr(engine, "_assemble_overflow_recovery_context", observe_recovery)
    result = engine.compress(messages, current_tokens=10_000_000)

    expected_anchor = None if storage == "stored-with-provenance" else older["content"]
    assert recovery_calls == [(expected_anchor, True)]
    assert _USER_BLOB in [row["content"] for row in result if row["role"] == "user"]


@pytest.mark.parametrize(
    "kind",
    [
        "edited-summary", "summary-with-user-suffix", "verified-summary", "verified-with-whitespace",
        "model-only", "placeholder", "over-cap-note",
    ],
)
def test_recovery_anchor_only_replaces_generated_rows(make_engine, kind):  # noqa: F811
    engine = make_engine()
    system = {"role": "system", "content": "You are helpful."}
    anchor = {"role": "user", "content": "OLDER-REAL: migrate billing"}
    head = [system, anchor]
    cap = count_messages_tokens(head)
    newest = {"role": "user", "content": "Earlier file reads. " * 30}

    if kind == "model-only":
        newest["display_metadata"] = {"model_only": True}
    elif kind == "placeholder":
        newest["content"] = _OVERFLOW_RECOVERY_PLACEHOLDER
    elif kind == "over-cap-note":
        newest["content"] = _OVERFLOW_RECOVERY_OVERCAP_NOTE.format(tokens=1234, cap=456)
    else:
        part = _add_summary_part(engine, newest["content"])
        assert engine._verified_lcm_summary_prefix_end(part) == len(part)
        if kind == "edited-summary":
            newest["content"] = part.replace("Earlier", "earlier", 1)
            assert engine._verified_lcm_summary_prefix_end(newest["content"]) is None
        elif kind == "summary-with-user-suffix":
            newest["content"] = part + " and what about item [3]"
            assert engine._verified_lcm_summary_prefix_end(newest["content"]) == len(part)
        elif kind == "verified-with-whitespace":
            newest["content"] = part + " \n\t"
        else:
            newest["content"] = part
        assert engine._looks_like_active_summary_blob(part)

    note = {"role": "user", "content": _OVERFLOW_RECOVERY_OVERCAP_NOTE.format(
        tokens=count_message_tokens(newest), cap=cap,
    )}
    assert cap < count_message_tokens(newest)
    assert cap < count_message_tokens(note)
    result = engine._assemble_overflow_recovery_context(
        system, [newest], cap, anchor, preserve_latest_user=True,
    )

    assert engine._recovery_floor_shortfall
    if kind in {"edited-summary", "summary-with-user-suffix"}:
        assert newest["content"] in [row["content"] for row in result if row["role"] == "user"]
    else:
        assert result == head
