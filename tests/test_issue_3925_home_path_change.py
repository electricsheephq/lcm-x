"""#3925: moving, copying, or linking Hermes' home folder does not re-store a compacted chat,
while two homes sharing one database still refuse each other's compaction commit proofs."""
from __future__ import annotations

import json
import shutil
import sqlite3
import sys
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import pytest

from hermes_lcm import host_uid_emit
from hermes_lcm.config import LCMConfig
from hermes_lcm.emission_projection import _descriptor_shape_is_well_formed
from hermes_lcm.engine import LCMEngine
from hermes_lcm.reconcile import _COMPACTION_COMMIT_PROOF_METADATA_PREFIX
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_581_582_store_complete_survival import summaries as summaries

PAD = " alpha beta gamma delta" * 24


def _make_dir_link(link: Path, target: Path) -> bool:
    """Create a directory symlink (or NTFS junction on Windows). Returns False if the OS denies link creation."""
    try:
        link.symlink_to(target, target_is_directory=True)
        return True
    except OSError:
        if sys.platform != "win32":
            raise
        try:
            import _winapi

            _winapi.CreateJunction(str(target), str(link))
            return True
        except OSError:
            return False


def _backup_sqlite(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    source = sqlite3.connect(src)
    target = sqlite3.connect(dst)
    try:
        source.backup(target)
    finally:
        target.close()
        source.close()


def _copy_home(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.name.startswith("lcm.db") or item.name.startswith("state.db"):
            continue
        dest = dst / item.name
        if item.is_dir():
            shutil.copytree(item, dest)
        else:
            shutil.copy2(item, dest)
    for db_name in ("lcm.db", "state.db"):
        if (src / db_name).exists():
            _backup_sqlite(src / db_name, dst / db_name)


def _merge_consecutive_users(messages: list[dict]) -> list[dict]:
    """Hermes' role-alternation repair: join adjacent string user rows."""
    merged: list[dict] = []
    for row in deepcopy(messages):
        prev = merged[-1] if merged else None
        if (
            prev is not None
            and prev.get("role") == "user"
            and row.get("role") == "user"
            and isinstance(prev.get("content"), str)
            and isinstance(row.get("content"), str)
        ):
            prev["content"] = prev["content"] + "\n\n" + row["content"]
            if row.get("message_uid"):
                prev["_absorbed_message_uids"] = [
                    *prev.get("_absorbed_message_uids", ()),
                    row["message_uid"],
                    *row.get("_absorbed_message_uids", ()),
                ]
            continue
        merged.append(row)
    return merged


def _turn(index: int, *, with_meta: bool) -> list[dict]:
    base_ts = 1_790_000_000.0 + index * 100.0
    user = {"role": "user", "content": f"[T{index:02d}] user turn {index}:{PAD}"}
    assistant = {"role": "assistant", "content": f"[T{index:02d}] assistant reply {index}:{PAD}"}
    if with_meta:
        user["timestamp"] = base_ts
        user["message_uid"] = f"uid-u-{index}"
        assistant["timestamp"] = base_ts + 5.0
        assistant["message_uid"] = f"uid-a-{index}"
    return [user, assistant]


def _strip_meta(messages: list[dict]) -> list[dict]:
    out = []
    for row in deepcopy(messages):
        for key in ("timestamp", "message_uid", "_absorbed_message_uids", "_tool_call_uids", "_tool_call_uid"):
            row.pop(key, None)
        out.append(row)
    return out


@contextmanager
def _opened(
    home: Path,
    *,
    database_path: str = "",
    allow_shared_database: bool = False,
    session_id: str = "S",
    conversation_id: str = "conv",
):
    engine = LCMEngine(
        config=LCMConfig(
            database_path=database_path,
            allow_shared_database=allow_shared_database,
            embeddings_enabled=False,
            temporal_rollups_enabled=False,
            fresh_tail_count=6,
            leaf_chunk_tokens=1,
            dynamic_leaf_chunk_enabled=False,
            threshold_full_sweep_enabled=False,
            survival_fit=False,
        ),
        hermes_home=str(home),
    )
    engine.on_session_start(
        session_id,
        platform="telegram",
        context_length=48_000,
        conversation_id=conversation_id,
    )
    try:
        yield engine
    finally:
        engine.shutdown()


def _build_chat(
    home: Path,
    *,
    compactions: int,
    with_meta: bool,
    database_path: str = "",
    allow_shared_database: bool = False,
    session_id: str = "S",
    conversation_id: str = "conv",
) -> tuple[list[dict], int, int]:
    """Build a chat with ``compactions`` forced compactions plus post-compaction turns.

    Returns ``(open_view, stored_count, next_turn_index)``.
    """
    home.mkdir(parents=True, exist_ok=True)
    _state_db(home, [(session_id, None, None)])
    view: list[dict] = []
    turn_idx = 0
    with _opened(
        home,
        database_path=database_path,
        allow_shared_database=allow_shared_database,
        session_id=session_id,
        conversation_id=conversation_id,
    ) as engine:
        for _ in range(compactions):
            for _ in range(8):
                view.extend(_turn(turn_idx, with_meta=with_meta))
                turn_idx += 1
                engine.ingest(deepcopy(view))
            compressed = engine.compress(deepcopy(view), current_tokens=40_000, force=True)
            assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
            engine.on_session_end(session_id, deepcopy(view))
            engine.on_session_start(
                session_id,
                boundary_reason="compression",
                old_session_id=session_id,
                platform="telegram",
                context_length=48_000,
                conversation_id=conversation_id,
            )
            view = _merge_consecutive_users(compressed)
            if with_meta:
                for pos, row in enumerate(view):
                    row.setdefault("message_uid", f"uid-emitted-{turn_idx}-{pos}")
                    row.setdefault("timestamp", 1_790_050_000.0 + turn_idx * 10.0 + pos)
            engine.ingest(deepcopy(view))
        for _ in range(4):
            view.extend(_turn(turn_idx, with_meta=with_meta))
            turn_idx += 1
            engine.ingest(deepcopy(view))
        if compactions:
            proof = engine._durable_commit_proof_payload()
            assert proof is not None and proof.get("emissions"), "expected durable v4 emission proof"
        stored_count = engine._store.get_session_count(session_id)
    return view, stored_count, turn_idx


@pytest.mark.parametrize(
    ("case", "compactions", "with_meta", "uid_mode"),
    [
        ("same-place", 2, False, "shadow"),
        ("home-copied-no-ids-no-times", 2, False, "shadow"),
        ("home-copied-ids-and-times-shadow", 2, True, "shadow"),
        ("home-copied-ids-and-times-on", 2, True, "on"),
        ("home-moved-old-path-gone", 2, False, "shadow"),
        ("linked-home-no-ids-no-times", 2, False, "shadow"),
        ("store-moved-only", 2, False, "shadow"),
        ("home-copied-never-compacted", 0, False, "shadow"),
    ],
)
def test_issue_3925_table_zero_extra_rows(tmp_path, monkeypatch, summaries, case, compactions, with_meta, uid_mode):
    """All 7 cases from #3925 must store 0 extra rows after restart + 1 new turn."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", uid_mode)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)

    home_a = tmp_path / "home-a"
    view, before_count, next_turn = _build_chat(home_a, compactions=compactions, with_meta=with_meta)

    target_home = home_a
    target_db = ""
    if case.startswith("home-copied"):
        target_home = tmp_path / "home-b"
        _copy_home(home_a, target_home)
    elif case == "home-moved-old-path-gone":
        target_home = tmp_path / "home-moved"
        home_a.rename(target_home)
    elif case == "linked-home-no-ids-no-times":
        target_home = tmp_path / "home-link"
        if not _make_dir_link(target_home, home_a):
            # Fallback when Windows sandbox denies both symlink and junction creation:
            # use a distinct path string resolving to the same directory.
            target_home = home_a / ".." / home_a.name
            assert str(target_home) != str(home_a)
            assert target_home.samefile(home_a)
    elif case == "store-moved-only":
        moved_db = tmp_path / "moved-store" / "lcm.db"
        _backup_sqlite(home_a / "lcm.db", moved_db)
        target_db = str(moved_db)

    incoming = deepcopy(view) if with_meta else _strip_meta(view)
    new_turn = _turn(next_turn, with_meta=with_meta)
    incoming.extend(new_turn)

    with _opened(target_home, database_path=target_db) as engine:
        engine.ingest(incoming)
        after_count = engine._store.get_session_count("S")
        extra_rows = after_count - before_count - len(new_turn)
        assert extra_rows == 0, (
            f"case={case}: expected 0 extra rows, got {extra_rows} "
            f"(before={before_count}, after={after_count}, new_turn={len(new_turn)})"
        )
        # Re-ingesting the same view must stay idempotent.
        engine.ingest(deepcopy(incoming))
        assert engine._store.get_session_count("S") == after_count


def test_copied_home_continues_compacting_cleanly(tmp_path, monkeypatch, summaries):
    """After reopening a copied home, a subsequent compaction carries prior emissions and writes the new home path."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "shadow")
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)

    home_a = tmp_path / "home-a"
    home_b = tmp_path / "home-b"
    view, before_count, next_turn = _build_chat(home_a, compactions=2, with_meta=False)
    _copy_home(home_a, home_b)

    with _opened(home_b) as engine:
        for _ in range(6):
            view.extend(_turn(next_turn, with_meta=False))
            next_turn += 1
            engine.ingest(deepcopy(view))
        assert engine._store.get_session_count("S") == before_count + 12
        compressed = engine.compress(deepcopy(view), current_tokens=40_000, force=True)
        assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
        engine.on_session_end("S", deepcopy(view))
        engine.on_session_start(
            "S",
            boundary_reason="compression",
            old_session_id="S",
            platform="telegram",
            context_length=48_000,
            conversation_id="conv",
        )
        view = _merge_consecutive_users(compressed)
        engine.ingest(deepcopy(view))
        raw = engine._store.read_metadata_json(
            engine._replay_snapshot_metadata_key(_COMPACTION_COMMIT_PROOF_METADATA_PREFIX)
        )
        assert raw is not None and raw["hermes_home"] == str(home_b)
        count_after = engine._store.get_session_count("S")

    with _opened(home_b) as engine:
        follow = [*deepcopy(view), *_turn(next_turn, with_meta=False)]
        engine.ingest(follow)
        assert engine._store.get_session_count("S") == count_after + 2


@pytest.mark.parametrize("allow_shared", [False, True], ids=["default", "shared-flag"])
def test_two_homes_sharing_external_store_refuse_each_others_proofs(tmp_path, monkeypatch, summaries, allow_shared):
    """Two distinct homes pointing at one shared database path must never adopt each other's compaction proofs."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "shadow")
    shared_db = tmp_path / "shared" / "lcm.db"
    home_a = tmp_path / "home-a"
    home_b = tmp_path / "home-b"

    view, _before_count, next_turn = _build_chat(
        home_a,
        compactions=1,
        with_meta=False,
        database_path=str(shared_db),
        allow_shared_database=allow_shared,
    )
    incoming = [*deepcopy(view), *_turn(next_turn, with_meta=False)]

    with _opened(home_b, database_path=str(shared_db), allow_shared_database=allow_shared) as engine_b:
        assert engine_b._durable_commit_proof_payload() is None
        assert engine_b._cursor_from_durable_commit_proof(incoming) is None


@pytest.mark.parametrize("allow_shared", [False, True], ids=["default", "shared-flag"])
@pytest.mark.parametrize("direction", ["owner-to-guest", "guest-to-owner"])
def test_two_homes_on_owners_store_refuse_each_others_proofs_both_ways(
    tmp_path, monkeypatch, summaries, allow_shared, direction,
):
    """Even when the shared database sits at home_a/lcm.db, neither home may adopt the other's compaction proof."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "shadow")
    home_a = tmp_path / "home-a"
    home_b = tmp_path / "home-b"
    owner_db = str(home_a / "lcm.db")

    if direction == "owner-to-guest":
        writer_home, writer_db = home_a, ""
        reader_home, reader_db = home_b, owner_db
    else:
        writer_home, writer_db = home_b, owner_db
        reader_home, reader_db = home_a, ""

    view, _before_count, next_turn = _build_chat(
        writer_home,
        compactions=1,
        with_meta=False,
        database_path=writer_db,
        allow_shared_database=allow_shared,
    )
    incoming = [*deepcopy(view), *_turn(next_turn, with_meta=False)]

    with _opened(reader_home, database_path=reader_db, allow_shared_database=allow_shared) as reader:
        assert reader._durable_commit_proof_payload() is None
        assert reader._cursor_from_durable_commit_proof(incoming) is None


def test_copied_home_drops_foreign_and_destination_scoped_descriptors(tmp_path, monkeypatch, summaries):
    """Descriptors whose scope differs from the original proof binding (including a third home or the
    destination home itself) must be dropped rather than kept or rebound when adopting a moved-home proof."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "shadow")
    home_a = tmp_path / "home-a"
    home_b = tmp_path / "home-b"
    _view, _before_count, _next_turn = _build_chat(home_a, compactions=1, with_meta=False)
    _copy_home(home_a, home_b)

    with _opened(home_b) as engine:
        key = engine._replay_snapshot_metadata_key(_COMPACTION_COMMIT_PROOF_METADATA_PREFIX)
        raw = engine._store.read_metadata_json(key)
        assert raw is not None and raw["emissions"]
        original_count = len(raw["emissions"])
        forged_third = deepcopy(raw["emissions"][0])
        forged_third["scope"]["hermes_home"] = str(tmp_path / "third-home")
        forged_third["output_occurrence"]["index"] = 9001
        forged_third["output_occurrence"]["of"] = 9003
        forged_dest = deepcopy(raw["emissions"][0])
        forged_dest["scope"]["hermes_home"] = str(home_b)
        forged_dest["output_occurrence"]["index"] = 9002
        forged_dest["output_occurrence"]["of"] = 9003
        assert _descriptor_shape_is_well_formed(forged_third)
        assert _descriptor_shape_is_well_formed(forged_dest)
        raw["emissions"].extend([forged_third, forged_dest])
        engine._store.write_metadata_json([key], json.dumps(raw, sort_keys=True))

        loaded = engine._durable_commit_proof_payload()
        assert loaded is not None
        assert loaded["hermes_home"] == str(home_b)
        assert len(loaded["emissions"]) == original_count
        assert all(item["scope"]["hermes_home"] == str(home_b) for item in loaded["emissions"])
        assert all(item["output_occurrence"]["index"] not in (9001, 9002) for item in loaded["emissions"])


def test_legacy_guest_proof_without_own_store_marker_is_refused_by_owner(tmp_path, monkeypatch, summaries):
    """A legacy proof written by guest B into A/lcm.db without any ownership marker must be refused by A."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "shadow")
    home_a = tmp_path / "home-a"
    home_b = tmp_path / "home-b"
    owner_db = str(home_a / "lcm.db")

    view, _before_count, next_turn = _build_chat(
        home_b,
        compactions=1,
        with_meta=False,
        database_path=owner_db,
        allow_shared_database=False,
    )
    with _opened(home_b, database_path=owner_db, allow_shared_database=False) as writer:
        key = writer._replay_snapshot_metadata_key(_COMPACTION_COMMIT_PROOF_METADATA_PREFIX)
        raw = writer._store.read_metadata_json(key)
        assert raw is not None and "own_store" not in raw
        raw.pop("own_store", None)
        raw.pop("shared_store", None)
        writer._store.write_metadata_json([key], json.dumps(raw, sort_keys=True))

    incoming = [*deepcopy(view), *_turn(next_turn, with_meta=False)]
    with _opened(home_a, allow_shared_database=False) as owner:
        assert owner._durable_commit_proof_payload() is None
        assert owner._cursor_from_durable_commit_proof(incoming) is None


def test_rekeyed_proof_after_moving_only_db_to_other_home_is_refused(tmp_path, monkeypatch, summaries):
    """If A writes an own-home proof, moves only its DB to B/lcm.db, and rekeys via database_path,
    the rekeyed proof must not carry own_store and B must refuse it."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "shadow")
    home_a = tmp_path / "home-a"
    home_b = tmp_path / "home-b"
    view, _before_count, next_turn = _build_chat(home_a, compactions=1, with_meta=True)

    moved_db = home_b / "lcm.db"
    _backup_sqlite(home_a / "lcm.db", moved_db)

    with _opened(home_a, database_path=str(moved_db), allow_shared_database=False) as engine_a:
        key = engine_a._replay_snapshot_metadata_key(_COMPACTION_COMMIT_PROOF_METADATA_PREFIX)
        before_raw = engine_a._store.read_metadata_json(key)
        assert before_raw is not None and before_raw.get("own_store") is True
        engine_a.ingest(deepcopy(view))
        # Insert an unstamped user row before the tail so an out-of-order ingest triggers proof rekeying.
        rekey_view = deepcopy(view)
        rekey_view.insert(-2, {"role": "user", "content": "steer: out-of-order insert before tail"})
        rekey_view.extend(_turn(next_turn, with_meta=True))
        engine_a.ingest(deepcopy(rekey_view))
        after_raw = engine_a._store.read_metadata_json(key)
        assert after_raw is not None
        assert after_raw["created_at"] != before_raw["created_at"]
        assert after_raw["hermes_home"] == str(home_a)
        assert "own_store" not in after_raw

    incoming = [*deepcopy(rekey_view), *_turn(next_turn + 1, with_meta=True)]
    with _opened(home_b, allow_shared_database=False) as engine_b:
        assert engine_b._durable_commit_proof_payload() is None
        assert engine_b._cursor_from_durable_commit_proof(incoming) is None
