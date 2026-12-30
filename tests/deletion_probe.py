"""Opt-in checks on generated stores. Run with -s and this file explicitly."""
import pytest

from hermes_lcm import command, store as sm
from hermes_lcm.vector_store import VectorStore


@pytest.mark.parametrize("route", ["store", "doctor"])
def test_random_stores(tmp_path, route):
    from tests.test_deleted_words import exercise

    failures = []
    for seed in range(200):
        residue = exercise(tmp_path / str(seed), route, seed)
        if residue:
            failures.append((seed, residue))
    print("RESIDUE", route, len(failures), failures[:1])
    assert not failures


@pytest.mark.parametrize("defect", ["skip_merge", "skip_checkpoint", "skip_blank", "skip_guard"])
def test_negative_controls(tmp_path, monkeypatch, defect):
    from tests.test_deleted_words import exercise, test_failed_delete_leaves_the_searchable_chat_and_pragma_unchanged
    from contextlib import nullcontext

    if defect == "skip_guard":
        monkeypatch.setattr(sm, "_sqlite_savepoint", lambda *a, **k: nullcontext())
        with pytest.raises(AssertionError):
            test_failed_delete_leaves_the_searchable_chat_and_pragma_unchanged(tmp_path, True)
        return
    if defect == "skip_merge":
        monkeypatch.setattr(sm, "_finish_deleted_words", lambda path: None)
    if defect == "skip_checkpoint":
        monkeypatch.setattr(sm, "held_checkpoint", lambda *a, **k: False)
    if defect == "skip_blank":
        def direct(c, predicate, args=()):
            return c.execute(f"DELETE FROM messages WHERE {predicate}", args)
        monkeypatch.setattr(sm, "delete_message_rows", direct)
    leaks = exercise(tmp_path, "store", 26)
    print(defect, leaks)
    assert leaks


def test_file_stores(tmp_path):
    from tests.test_deleted_files import exercise_files

    for seed in range(200):
        exercise_files(tmp_path / str(seed), seed)


@pytest.mark.parametrize("defect", [
    "ignore_owner", "ignore_reference", "ignore_prepared", "lose_shared", "keep_vectors"])
def test_file_controls(tmp_path, monkeypatch, defect):
    from tests import test_deleted_files as checks

    e = checks.make_engine(tmp_path)
    try:
        if defect == "ignore_owner":
            monkeypatch.setattr(command, "_file_owner", lambda _: "gone")
            with pytest.raises(AssertionError):
                checks.test_clean_leaves_the_other_stores_files_in_the_shared_folder(tmp_path / "stores", "a")
        if defect == "ignore_reference":
            monkeypatch.setattr(command, "_still_named", lambda *_: False)
            with pytest.raises(AssertionError):
                checks.test_branch_keeps_file_named_after_a_session_in_tool_arguments(e, 'a"b')
        if defect == "ignore_prepared":
            from types import SimpleNamespace
            monkeypatch.setattr(command, "prep_file", SimpleNamespace(folder=lambda _: tmp_path / "empty"))
            with pytest.raises(AssertionError):
                checks.exercise_files(tmp_path / "prepared", 1)
        if defect == "lose_shared":
            def skip(c, scope):
                c.execute("CREATE TEMP TABLE clean_shared(id INTEGER PRIMARY KEY)")
                return 0
            monkeypatch.setattr(command, "_shared_summaries", skip)
            with pytest.raises(AssertionError):
                checks.test_deleted_vectors_are_gone_and_mixed_summaries_stay(e, False)
        if defect == "keep_vectors":
            monkeypatch.setattr(VectorStore, "purge_embedding_batch_on_connection", lambda *args: 0)
            with pytest.raises(AssertionError):
                checks.test_deleted_vectors_are_gone_and_mixed_summaries_stay(e, False)
    finally:
        e._dag.close()
        e._store.close()
