"""Chats from before the marked summary (#3126) hold our summary and the first kept question in ONE row, without Hermes' key.

A build that gives the summary its own row never writes that row again, but it must still read it in old chats. The fixture
``old_joined_rows`` makes such a build write the old row, for tests of those readers only. It changes what the engine returns, so
each test asks for it by name; it is never on for a whole file. A build that still writes the row itself is left alone. The code
is the emitter as it was on aaf866241.
"""
import hashlib

import pytest

from hermes_lcm import host_uid_emit
from hermes_lcm.engine import LCMEngine, _PRESERVED_OBJECTIVE_CONTEXT_PREFIX
from hermes_lcm.reconcile import _emission_identity


def write_old_joined_rows(monkeypatch):
    if hasattr(LCMEngine, "_emit_summary_carrier"):   # this build still writes the row itself
        return
    mint = LCMEngine._mint_assembled_engine_uids

    def joined(self, result, candidates, summary, recall, context, tail):
        first = tail[0] if tail else {}
        if not (summary is not None and len(result) == 1 and result[0] is summary and summary.get("role") == "user"
                and first.get("role") == "user" and isinstance(first.get("content"), str)
                and not self._has_independent_api_content(first) and any(m.get("role") == "user" for m in tail[1:])):
            return mint(self, result, candidates, summary, recall, context, tail)
        row = {"role": "user", "content": f"{summary['content']}\n\n{first['content']}"}
        if self._generated_context_carrier_remainder(row) != first["content"]:
            return mint(self, result, candidates, summary, recall, context, tail)
        ids = self._get_store_ids_for_messages([first])
        for candidate in candidates:
            if candidate.get("row") is summary:
                candidate.update(kind="carrier", span=f"{summary['content']}\n\n", row=row, full_identity=_emission_identity(row),
                                 retained_source={"store_id": ids[0]} if ids else None)
        result[0] = row
        del tail[0]
        if host_uid_emit.identity_emit_enabled():
            text = summary["content"]
            kind = "objective" if text.lstrip().startswith(_PRESERVED_OBJECTIVE_CONTEXT_PREFIX) else "summary"
            self._mint_engine_uids([(row, kind, hashlib.sha256(text.encode("utf-8")).hexdigest(), "carrier")],
                                   taken=(m.get("message_uid") for m in tail))
            host_uid_emit.record_absorbed_message(row, first)
            for candidate in candidates:
                if candidate.get("row") is row and row.get("message_uid"):
                    candidate["engine_uid"] = row["message_uid"]

    monkeypatch.setattr(LCMEngine, "_mint_assembled_engine_uids", joined)
    assemble = LCMEngine._assemble_context   # ``joined`` shortens the tail in place: never the caller's own list
    monkeypatch.setattr(LCMEngine, "_assemble_context",
                        lambda self, system_msg, tail_messages, *a, **k: assemble(self, system_msg, list(tail_messages), *a, **k))


@pytest.fixture
def old_joined_rows():
    with pytest.MonkeyPatch.context() as patch:   # its own patch: a test's ``monkeypatch.undo()`` leaves it in place
        write_old_joined_rows(patch)
        yield
