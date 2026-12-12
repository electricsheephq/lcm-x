"""Drive the real Hermes gateway cold /compress callbacks with LCM-X."""

from pathlib import Path
import subprocess
import textwrap

import pytest

from tests.test_real_host_bypass_cooldown_wire import _hermes_python

_REPO = Path(__file__).resolve().parents[1]
_PROBE = textwrap.dedent(
    """
    import asyncio
    from contextlib import ExitStack, nullcontext
    import importlib.util
    import os
    from pathlib import Path
    import sys
    from types import SimpleNamespace
    from unittest.mock import patch

    try:
        from gateway import session_mutation_compress as gateway_compress
    except ImportError as exc:
        if exc.name not in {"gateway", "gateway.session_mutation_compress"}:
            raise
        gateway_compress = None
    if not hasattr(gateway_compress, "_plugin_engine"):
        print("Hermes has no cold plugin engine route")
        raise SystemExit(77)

    import hermes_state
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    root = Path(os.environ["PROBE_REPO"])
    spec = importlib.util.spec_from_file_location(
        "hermes_lcm", root / "__init__.py", submodule_search_locations=[str(root)]
    )
    sys.modules["hermes_lcm"] = importlib.util.module_from_spec(spec)
    from hermes_lcm import engine as engine_module, survival_fit, tokens
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.engine import LCMEngine

    session, platform, conversation = "s1", "telegram", "agent:main:telegram:1"
    home = Path(os.environ["HERMES_HOME"])
    proto = LCMEngine(config=LCMConfig(
        database_path=str(home / "lcm.db"), fresh_tail_count=8, fresh_tail_max_tokens=0,
        leaf_chunk_tokens=1000, dynamic_leaf_chunk_max=1000, dynamic_leaf_chunk_enabled=False,
        threshold_full_sweep_enabled=False, incremental_max_depth=0, l3_truncate_tokens=50,
        fresh_tail_pressure_yield_enabled=False, embeddings_enabled=False, temporal_rollups_enabled=False,
    ), hermes_home=str(home))
    warm = proto.clone_for_agent()
    cold = None

    def turns(count, tag, start):
        return [
            {"role": role, "content": f"{tag}-{i}-{role} " + pad * 300,
             "message_uid": f"{tag}-{i}-{role}", "timestamp": start + 2 * i + offset}
            for i in range(count) for offset, (role, pad) in enumerate((
                ("user", " one"), ("assistant", " two"),
            ))
        ]

    with ExitStack() as stack:
        stack.enter_context(patch.object(survival_fit, "_host_estimate", lambda messages: None))
        stack.enter_context(patch.object(tokens, "count_tokens", lambda text: len(text) // 4 if text else 0))
        stack.enter_context(patch.object(engine_module, "summarize_with_escalation",
                                         return_value=("Earlier turns.\\nExpand for details about: turns", 1)))
        stack.enter_context(patch.object(hermes_state, "_warned", True))
        closes = []
        close = hermes_state.SessionDB.close

        def record_close(db):
            closes.append(db)
            close(db)

        stack.enter_context(patch.object(hermes_state.SessionDB, "close", record_close))
        stack.enter_context(patch("agent.agent_init._select_context_engine", lambda config: proto.clone_for_agent()))
        stack.enter_context(patch("agent.model_metadata.get_model_context_length", lambda *a, **k: 128_000))
        stack.enter_context(patch("gateway.session_policy.restore_policy",
                                  lambda policy: SimpleNamespace(safe_mode=False, config=lambda authority: {})))
        stack.enter_context(patch("gateway.session_policy.policy_scope",
                                  lambda policy, authority=None: nullcontext()))
        try:
            warm.on_session_start(session, conversation_id=conversation, platform=platform, context_length=128_000)
            view = warm.compress(turns(12, "first", 1_700_000_000), current_tokens=90_000, force=True)
            assert view[0]["content"].startswith("[Recent Summary ")
            view = [
                {**row, "message_uid": row.get("message_uid") or f"head-{i}",
                 "timestamp": row.get("timestamp") or 1_700_050_000 + i}
                for i, row in enumerate(view)
            ] + turns(20, "later", 1_700_100_000)
            warm.ingest(view)
            frontier = warm._store_complete_frontier()
            warm.shutdown()
            with open_persistence(profile_scope(), eager=True) as store:
                store.sessions.create(NewSession(session_id=session, source=platform, model="test/model"))
                for row in view:
                    store.messages.append(session, NewMessage.from_live(row))
                runner = SimpleNamespace(_resolve_session_agent_runtime=lambda **kw: ("test/model", {}))
                authority = SimpleNamespace(runner=runner, persistence=store, profile_id=str(store.scope.profile_dir))
                live = SimpleNamespace(source=SimpleNamespace(platform=platform), route=conversation)
                snapshot = {"receipt": {"policy": {}}, "target": session}

                async def run():
                    prepared = await gateway_compress.prepare_compress(
                        authority, live, {"focus": "turns"}, {"snapshot": snapshot})
                    owner = prepared["engine_owner"]
                    engine = owner.context_compressor
                    db = engine._host_session_db
                    assert isinstance(db, hermes_state.SessionDB)
                    receipt = {"target_session_id": session, "previous_target_session_id": session}
                    await gateway_compress.finish_compress_engine(authority, prepared, receipt)
                    assert closes == [db]
                    return prepared["messages"], engine

                result, cold = asyncio.run(run())
                assert result[0]["content"].startswith("[Recent Summary ")
                assert len(result) < len(view)
                state = cold._lifecycle.get_by_session(session)
                assert state.conversation_id == conversation
                assert state.current_session_id is None
                assert state.last_finalized_session_id == session
                assert state.last_finalized_frontier_store_id > frontier
                assert engine_module._ACTIVE_ENGINES_BY_SESSION_ID.get(session) is None
                assert engine_module._ACTIVE_ENGINES_BY_CONVERSATION_ID.get(conversation) is None
        finally:
            if cold is not None:
                cold.shutdown()
            warm.shutdown()
            proto.shutdown()
    """
)


def test_real_gateway_cold_compress(tmp_path):
    host = _hermes_python()
    if host is None:
        pytest.skip("no real Hermes runtime available")
    python, source = host
    home = tmp_path / "hermes-home"
    home.mkdir()
    completed = subprocess.run(
        [python, "-B", "-c", _PROBE], cwd=source or None, capture_output=True, text=True, timeout=60, check=False,
        env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "HERMES_HOME": str(home),
             "PROBE_REPO": str(_REPO), "TMPDIR": str(tmp_path), "HERMES_DISABLE_LAZY_INSTALLS": "1"},
    )
    if completed.returncode == 77:
        pytest.skip(completed.stdout.strip())
    assert completed.returncode == 0, completed.stdout + completed.stderr
