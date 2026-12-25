"""A float32 index with sign bits, built while ``LCM_EMBEDDING_BINARY_PRESCREEN`` existed (removed in v0.36.0).

  (a) it stays in use: warmup goes on with it, new vectors get their sign bits, nothing is embedded again;
  (b) a new store never gets one, whatever the setting says; and
  (c) an index whose sign bits are only PARTIAL never takes the two-stage INNER-JOIN path (which would leave out
      the vectors without them); it falls back to the exact scan so every vector is scored.
"""
from __future__ import annotations


import hermes_lcm.vector_store as vector_store_module
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.ingest_policy import EmbeddingIdentity
from hermes_lcm.vector_store import _BINARY_PRESCREEN_REVISION_TAG as TAG
from hermes_lcm.vector_store import VectorStore, _pack_sign_bits


MODEL = "flip-model"
PROVIDER = "local"
DIM = 3


def _expire_after_first_prescreen_batch(deadline, scanned_rows):
    """Position-keyed deadline stub: expire once the first prescreen batch
    has completed (scanned_rows >= 1), regardless of clock call patterns."""
    return deadline is not None and scanned_rows >= 1


def _add_summary(dag: SummaryDAG, *, created_at: float) -> int:
    return dag.add_node(
        SummaryNode(
            session_id="conversation-a",
            summary=f"summary at {created_at}",
            source_token_count=100,
            created_at=created_at,
            earliest_at=created_at,
            latest_at=created_at,
        )
    )


def _record(store: VectorStore, node_id: int, vec) -> None:
    identity = store.capture_identity(MODEL)
    store.record_embedding(node_id, "summary", MODEL, vec, identity=identity)


def _count(store, table):
    return store.connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_an_index_with_sign_bits_stays_in_use(tmp_path):
    db_path = tmp_path / "vectors.db"
    dag = SummaryDAG(db_path)
    store = VectorStore(db_path, config=LCMConfig())
    try:
        old = store.register_profile(MODEL, PROVIDER, DIM, revision=TAG)  # what v0.35.0 did with the setting on
        first = _add_summary(dag, created_at=1.0)
        _record(store, first, [1.0, 0.0, 0.0])

        assert store.register_profile(MODEL, PROVIDER, DIM) == old
        _record(store, _add_summary(dag, created_at=2.0), [0.0, 1.0, 0.0])
        assert _count(store, "lcm_embedding_vectors") == _count(store, "lcm_embedding_binary") == 2
        found = store.knn([1.0, 0.0, 0.0], k=1, model=MODEL)
        assert (found.coverage, found[0][0]) == ("full_approx", str(first))

        # Another model in between does not lose it: there is no plain index of this model to go to.
        store.register_profile("another-model", PROVIDER, DIM)
        assert store.register_profile(MODEL, PROVIDER, DIM) == old
        # The other corpus and the other dtype have nothing to do with it.
        chunk = store.register_profile(MODEL, PROVIDER, DIM, task="chunk")
        int8 = store.register_profile(MODEL, PROVIDER, DIM, dtype="int8")
        revisions = dict(store.connection.execute("SELECT identity_hash, revision FROM lcm_embedding_profile").fetchall())
        assert revisions[chunk] == revisions[int8] == "" and revisions[old] == TAG
    finally:
        store.close()
        dag.close()


def test_a_plain_index_in_use_is_not_left_for_an_older_one_with_sign_bits(tmp_path):
    store = VectorStore(tmp_path / "vectors.db", config=LCMConfig())
    try:
        store.register_profile(MODEL, PROVIDER, DIM, revision=TAG)
        plain = EmbeddingIdentity.canonical(PROVIDER, MODEL, "", DIM, "float32", "little", "summary")
        store.connection.execute(  # v0.35.0 with the setting switched off again
            "INSERT INTO lcm_embedding_profile(identity_hash, provider, model_name, revision, dim, dtype, byteorder, "
            "task, registered_at, active, data_version) VALUES(?, ?, ?, '', ?, 'float32', 'little', 'summary', '2', 1, 0)",
            (plain.identity_hash, PROVIDER, MODEL, DIM))
        store.connection.execute("UPDATE lcm_embedding_profile SET active = 0 WHERE revision = ?", (TAG,))
        store.connection.commit()
        assert store.register_profile(MODEL, PROVIDER, DIM) == plain.identity_hash
    finally:
        store.close()


def test_a_new_index_never_gets_sign_bits(tmp_path):
    dag = SummaryDAG(tmp_path / "vectors.db")
    store = VectorStore(tmp_path / "vectors.db", config=LCMConfig(embedding_binary_prescreen=True))
    try:
        store.register_profile(MODEL, PROVIDER, DIM)
        assert store.capture_identity(MODEL).revision == ""
        node = _add_summary(dag, created_at=1.0)
        _record(store, node, [1.0, 0.0, 0.0])
        assert _count(store, "lcm_embedding_binary") == 0
        assert store.knn([1.0, 0.0, 0.0], k=1, model=MODEL).coverage == "full"
    finally:
        store.close()
        dag.close()


def test_partial_binary_corpus_falls_back_to_exact_scan(tmp_path):
    """A float32 identity with SOME sign-bit rows scores EVERY vector.

    Directly seeds the mixed state (a cloud index of before v0.36.0 that went on without
    sign bits) and asserts the two-stage path is gated on a fully-synced binary corpus: partial
    binary -> exact scan, so the binary-less vectors are NOT silently excluded by
    the INNER JOIN.
    """
    db_path = tmp_path / "vectors.db"
    dag = SummaryDAG(db_path)
    config = LCMConfig()
    store = VectorStore(db_path, config=config)
    identity = store.register_profile(MODEL, PROVIDER, DIM)

    node_x = _add_summary(dag, created_at=1.0)
    node_y = _add_summary(dag, created_at=2.0)
    _record(store, node_x, [1.0, 0.0, 0.0])
    _record(store, node_y, [0.0, 1.0, 0.0])

    # Inject ONE sign-bit row directly, mimicking a single older write into
    # the populated identity (vector-count=2, binary-count=1 -> partial).
    store.connection.execute(
        "INSERT INTO lcm_embedding_binary(embedded_id, identity_hash, bits) "
        "VALUES(?, ?, ?)",
        (str(node_y), identity, _pack_sign_bits([0.0, 1.0, 0.0])),
    )
    # The identity is NOT fully synced, so the two-stage path is declined.
    assert store._has_binary(identity, chunk=False) is True
    assert store._binary_fully_synced(identity, chunk=False) is False

    result = store.knn([1.0, 0.0, 0.0], k=5, model=MODEL)
    ids = {row[0] for row in result}
    # Both vectors are scored -- the binary-less node_x (the strongest match) is
    # NOT excluded by a partial INNER JOIN.
    assert str(node_x) in ids
    assert str(node_y) in ids
    assert result[0][0] == str(node_x)
    store.close()
    dag.close()


def test_scan_bounds_route_a_synced_binary_identity_to_the_exact_scan(tmp_path):
    """Review finding 3: a fully-synced binary identity returned ``full_approx``
    BEFORE the scan limits were consulted, so recall_scan_max_rows and
    recall_scan_budget_s were silently ignored on those profiles. A requested
    hard bound must reach every scan path and report bounded coverage."""
    db_path = tmp_path / "bounded-prescreen.db"
    dag = SummaryDAG(db_path)
    config = LCMConfig()
    store = VectorStore(db_path, config=config)
    store.register_profile(MODEL, PROVIDER, DIM, revision=TAG)
    oldest = _add_summary(dag, created_at=1.0)
    _record(store, oldest, [1.0, 0.0, 0.0])
    for index in range(1, 4):
        _record(store, _add_summary(dag, created_at=1.0 + index), [0.0, 1.0, 0.0])
    assert store._binary_fully_synced(store._current_profile()["identity_hash"], chunk=False)

    # Unbounded: the two-stage path still runs and discloses its approximation.
    unbounded = store.knn([1.0, 0.0, 0.0], k=1, model=MODEL, full_scan=True)
    assert unbounded.coverage == "full_approx"

    capped = store.knn(
        [1.0, 0.0, 0.0], k=1, model=MODEL, full_scan=True, scan_max_rows=1
    )
    assert capped.coverage == "bounded"
    assert capped.scanned == 1
    assert capped.total == 4
    assert [row[0] for row in capped] != [str(oldest)]  # oldest is outside the cap

    budgeted = store.knn(
        [1.0, 0.0, 0.0], k=1, model=MODEL, full_scan=True, scan_budget_s=0.0001
    )
    assert budgeted.coverage in {"full", "bounded"}  # exact path, never full_approx
    store.close()
    dag.close()


def test_deadline_bounds_a_synced_binary_summary_prescreen(tmp_path, monkeypatch):
    """An expired deadline bounds the prescreen without changing its live path."""
    db_path = tmp_path / "deadline-prescreen.db"
    dag = SummaryDAG(db_path)
    store = VectorStore(
        db_path,
        config=LCMConfig(),
        bounded_scan_rows=1,
    )
    store.register_profile(MODEL, PROVIDER, DIM, revision=TAG)
    _record(store, _add_summary(dag, created_at=1.0), [1.0, 0.0, 0.0])
    _record(store, _add_summary(dag, created_at=2.0), [0.0, 1.0, 0.0])

    unbounded = store.knn([1.0, 0.0, 0.0], k=1, model=MODEL, full_scan=True)
    monkeypatch.setattr(
        vector_store_module,
        "_prescreen_deadline_expired",
        _expire_after_first_prescreen_batch,
    )
    monkeypatch.setattr(
        store,
        "_count_embedded_vectors",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("deadline expiry must not start COUNT(*)")
        ),
    )
    expired = store.knn(
        [1.0, 0.0, 0.0],
        k=1,
        model=MODEL,
        full_scan=True,
        # A genuinely-future deadline: only the patched position-keyed seam
        # trips; the real clock never expires the load path.
        deadline=vector_store_module._monotonic() + 60.0,
    )

    assert unbounded.coverage == "full_approx"
    assert expired.coverage == "bounded"
    assert expired.scanned == 1
    assert expired.total == 2
    store.close()
    dag.close()
