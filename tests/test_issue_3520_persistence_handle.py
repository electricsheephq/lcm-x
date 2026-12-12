"""The two host recovery jobs can read through either Hermes handle."""

from collections import Counter
from types import SimpleNamespace

import pytest

from hermes_lcm import host_row_recovery as recovery, unended_catchup as catchup
from tests.test_issue_2042_unended_catchup import BOUNDARY, MARKER, NOW, Case, failed_rows
from tests.test_issue_2624_host_row_recovery import C, Host, _make_case, assert_suffix, tools
from tests.test_issue_3506_cold_compress import make  # noqa: F401


def persistence_for(host):
    def read_conversation(session_id):
        return [SimpleNamespace(as_openai_message=lambda row=row: row)
                for row in host.get_messages_as_conversation(session_id)]

    return SimpleNamespace(messages=SimpleNamespace(read_conversation=read_conversation),
                           lineage=SimpleNamespace(tip=host.get_compression_tip))


@pytest.mark.parametrize("missing_read", ["messages", "lineage"])
def test_bind_selects_a_complete_persistence_handle(make, missing_read):  # noqa: F811
    engine = make()
    sid = "test"
    old = Host({sid: [{"role": "user", "content": "old"}]}, tip="old-tip")
    new = Host({sid: [{"role": "user", "content": "new"}]}, tip="new-tip")
    persistence = persistence_for(new)
    incomplete = persistence_for(new)
    delattr(incomplete, missing_read)

    engine.bind_session_state(old, sid)
    assert engine._host_session_db is old
    engine.bind_session_state(old, sid, persistence=persistence)
    reader = engine._host_session_db
    assert reader.get_messages_as_conversation(sid) == new.lists[sid]
    assert reader.get_compression_tip(sid) == "new-tip"
    assert recovery._handle_reason(reader) is None
    engine.bind_session_state(session_id=sid)
    assert engine._host_session_db is reader

    engine.bind_session_state(old, sid, persistence=incomplete)
    assert engine._host_session_db is old
    engine.bind_session_state(session_id=sid, persistence=incomplete)
    assert engine._host_session_db is old
    engine.bind_session_state(session_id=sid, persistence=persistence)
    assert engine._host_session_db.get_messages_as_conversation(sid) == new.lists[sid]


def test_host_row_recovery_stores_the_same_suffix(tmp_path, monkeypatch, caplog):
    suffix = tools()
    saved = []
    for label, factory in (("legacy", None), ("persistence", persistence_for)):
        engines = []
        try:
            with monkeypatch.context() as patch:
                case = _make_case(tmp_path / label, patch, caplog, engines, persistence_factory=factory)
                case.host.lists[C] = case.prefix + suffix
                assert not case.run()
                rows = assert_suffix(case, suffix)
                saved.append([case.live._store.to_openai_msg(row) for row in rows])
        finally:
            for engine in engines:
                engine._unregister_active_engine_binding()
                engine._close_storage()
    assert saved[0] == saved[1]


def test_unended_catchup_retries_failed_reads_and_stores_the_same_rows(tmp_path, monkeypatch):
    saved = []
    for label in ("legacy", "persistence"):
        case = Case(tmp_path / label)
        try:
            with monkeypatch.context() as patch:
                jobs = []
                patch.setattr(catchup, "_MARKERS", {})
                patch.setattr(catchup, "_SEEN", {})
                patch.setattr(catchup._HOST_ROW_RECOVERY_SCHEDULER, "schedule",
                              lambda key, job: not key[0].startswith("unended-catchup:") or not jobs.append(job))
                case.host.write(boundary=BOUNDARY)
                kwargs = ({"session_db": case.host} if label == "legacy"
                          else {"persistence": persistence_for(case.host)})

                def start():
                    engine = case.new_engine()
                    engine.bind_session_state(session_id="next", **kwargs)
                    engine.on_session_start("next", platform="desktop", context_length=128_000)

                patch.setattr(catchup, "_now", lambda: MARKER)
                start()
                patch.setattr(catchup, "_now", lambda: NOW)
                if label == "persistence":
                    def closed(session_id):
                        raise RuntimeError("closed host store")

                    before = Counter(catchup.unended_catchup_counts())
                    with patch.context() as failing:
                        failing.setattr(kwargs["persistence"].messages, "read_conversation", closed)
                        jobs.pop()()
                    assert catchup.unended_catchup_counts()["worker_error"] == before["worker_error"] + 1
                    assert case.rows() == []
                    catchup._SEEN.clear()
                    catchup._MARKERS.clear()
                    start()
                jobs.pop()()
                rows = case.assert_rows(failed_rows())
                saved.append([case.engine._store.to_openai_msg(row) for row in rows])
        finally:
            case.close()
    assert saved[0] == saved[1]
