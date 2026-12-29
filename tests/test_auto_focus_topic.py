"""User content and synthetic context stay out of the summary topic."""

from pathlib import Path

import pytest

from hermes_lcm.engine import LCMEngine
from tests import test_prepared_merges_worker as prepared
from tests.test_787_slice1_background_leaf_prep import _view

make_engine, model, prep = prepared.make_engine, prepared.model, prepared.prep


def test_default_engine_uses_per_test_database(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    for name in ("HERMES_PROFILE", "LCM_HERMES_BASE_DIR", "LCM_LARGE_OUTPUT_EXTERNALIZATION_PATH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("LCM_DATABASE_PATH", str(home / "lcm.db"))
    engine = LCMEngine(config=None)
    try:
        identity = engine.get_status()["runtime_identity"]
        assert Path(identity["database_path"]) == home / "lcm.db"
        assert identity["database_path_source"] == "config.database_path"
    finally:
        engine.shutdown()


@pytest.mark.parametrize("summary", [
    "[CONTEXT COMPACTION -- REFERENCE ONLY] Old summary content",
    "[CONTEXT SUMMARY]: test",
    "Earlier turns have been compacted...",
    "Earlier turns were compacted...",
])
def test_user_role_summary_is_recognized_as_scaffolding(tmp_path, summary):
    engine = LCMEngine(config=None, hermes_home=str(tmp_path))
    try:
        assert engine._is_scaffold_shaped_user_message({"role": "user", "content": summary})
        assert not engine._is_scaffold_shaped_user_message({"role": "user", "content": "Check the permits."})
    finally:
        engine.shutdown()


def test_ingest_redacts_sensitive_text_before_compaction(make_engine):
    engine = make_engine(sensitive_patterns_enabled=True,
                         sensitive_patterns=["api_key", "bearer_token", "password_assignment"])
    working = engine._ingest_messages([
        {"role": "user", "content": "api_key: sk-proj-abc123def456ghi789 and check the deployment"},
        {"role": "user", "content": "password: supersecret1234 and Authorization: Bearer eyJhbGciOiJIUzI1NiJ9"},
    ])
    assert "check the deployment" in str(working)
    assert "sk-proj-abc123def456ghi789" not in str(working)
    assert "supersecret1234" not in str(working)
    assert "eyJhbGciOiJIUzI1NiJ9" not in str(working)


@pytest.mark.parametrize("structured", [False, True])
def test_sensitive_user_text_never_becomes_a_topic(make_engine, model, structured):
    engine = make_engine(background_leaf_prep_enabled=False, background_merge_prep_enabled=False,
                         summary_prefix_target_tokens=1200, sensitive_patterns_enabled=True,
                         sensitive_patterns=["api_key", "bearer_token", "password_assignment"])
    prepared._add_nodes(engine)
    view = _view(12)
    text = "password: supersecret1234 and Authorization: Bearer eyJhbGciOiJIUzI1NiJ9-abcdefgh"
    view[-2]["content"] = [{"type": "text", "text": text}] if structured else text
    view[-4]["content"] = "api_key: sk-proj-abc123def456ghi789 and check the deployment"
    engine.compress(view, current_tokens=55_000)
    assert {kind for kind, *_ in model} == {"leaf", "merge"}
    for _, prompt, *_ in model:
        assert "Primary focus:" not in prompt
        assert "sk-proj-abc123def456ghi789" not in prompt
        assert "supersecret1234" not in prompt
        assert "eyJhbGciOiJIUzI1NiJ9" not in prompt
