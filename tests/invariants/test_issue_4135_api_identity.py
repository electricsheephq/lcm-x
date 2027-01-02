"""I1: the API session is shared by clients that begin alike. Even their clocks can agree."""

import pytest

from tests.test_issue_4135_api_history import LCMConfig, LCMEngine, Server, ids_as_by_default as ids_as_by_default


@pytest.mark.parametrize("mode", ["shadow", "on"])
def test_opening_replayed_then_repeated_with_new_ids(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    server = Server(tmp_path / "home")
    first = [server.stamped("user", "hi"), server.stamped("assistant", "done")]
    second = [dict(row, message_uid="other-" + row["message_uid"]) for row in first]
    for turn in (first, first, second, second):
        engine = LCMEngine(config=LCMConfig(**server.config), hermes_home=str(server.path))
        try:
            engine.on_session_start("S", platform="api_server", context_length=48_000, conversation_id="conv")
            engine.ingest([dict(row) for row in turn])
        finally:
            engine.shutdown()
    assert server.stored() == ["hi", "done", "hi", "done"]


@pytest.mark.parametrize("mode", ["off", "shadow", "on"])
def test_opening_read_again_without_the_identity_anchor(tmp_path, monkeypatch, mode):
    """With the anchor switched off nothing could recognise the turn by its time, so the older matching does it."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    monkeypatch.setenv("LCM_IDENTITY_ANCHOR", "off")
    server = Server(tmp_path / "home")
    turn = [server.stamped("user", "hi"), server.stamped("assistant", "done")]
    for _ in range(3):
        engine = LCMEngine(config=LCMConfig(**server.config), hermes_home=str(server.path))
        try:
            engine.on_session_start("S", platform="api_server", context_length=48_000, conversation_id="conv")
            engine.ingest([dict(row) for row in turn])
        finally:
            engine.shutdown()
    assert server.stored() == ["hi", "done"]
