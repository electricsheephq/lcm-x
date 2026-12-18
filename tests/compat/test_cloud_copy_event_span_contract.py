"""Both store-contract versions can be checked without modifying a replica."""

import json
from types import SimpleNamespace

from hermes_lcm import cloud_copy
from hermes_lcm.dag import SummaryDAG, SummaryNode
from tests.compat import test_cloud_copy_outside_in as copies


V2_DIGEST = "sha256:3818b2f6eebec8b3d6e00707ebc2b46e70c970f039671e79c0bdfa94dc0abac0"
V3_DIGEST = "sha256:9a5ef73f47a8bf1c92119f3d65bd07abac674632735fd82b7f74606239d5aef8"
EVENT_COLUMNS = ("event_earliest_at", "event_latest_at", "event_span_state")


def _replica(tmp_path, monkeypatch, version, digest):
    origin = copies.make_origin(tmp_path / "source", copies.FIRST)
    dag = SummaryDAG(origin.database)
    try:
        source_id = copies.query(origin.database, "SELECT min(store_id) FROM messages")[0][0]
        dag.add_node(SummaryNode(session_id="s1", summary="Synthetic summary", source_ids=[source_id]))
    finally:
        dag.close()
    if version == 2:
        copies.sql(origin.database, "DROP INDEX idx_nodes_session_event_latest",
                   *(f"ALTER TABLE summary_nodes DROP COLUMN {column}" for column in EVENT_COLUMNS))
    _, _, tables = copies.contract()
    monkeypatch.setattr(copies, "contract", lambda: (version, digest, tables))
    return copies.cut(origin, tmp_path, 1)


def _check_replica(tmp_path, replica, version, digest):
    objects = tmp_path / "objects"
    before = copies.tree(replica.copy, replica.origin, objects)
    manifest = replica.manifest.read_bytes()
    prefix = f"copy/{copies.COPY_ID}"

    def get(key):
        assert key == f"{prefix}/gen/1.json"
        return replica.manifest.read_bytes()

    head, raw = cloud_copy._head(SimpleNamespace(get=get), prefix, copies.COPY_ID, generation=1)
    assert raw == manifest
    assert head["stamp"]["contract"] == {"version": version, "digest": digest}
    code, report = copies.check(SimpleNamespace(root=tmp_path, copy=replica.copy, origin=replica.origin,
                                              manifest=replica.manifest, objects=objects))
    assert code == 0 and report["pass"] and report["database_read"] == "rebuilt", report
    assert replica.manifest.read_bytes() == manifest
    assert (replica.copy / "lcm.db").read_bytes() == replica.data
    assert copies.tree(replica.copy, replica.origin, objects) == before


def test_cloud_copy_accepts_version_2_replica(tmp_path, monkeypatch):
    replica = _replica(tmp_path, monkeypatch, 2, V2_DIGEST)
    names = {column[1] for column in copies.query(replica.copy / "lcm.db", "PRAGMA table_info(summary_nodes)")}
    assert not names.intersection(EVENT_COLUMNS)
    # Compare against an origin that has gained the columns since this replica was made.
    copies.sql(replica.origin / "lcm.db", "ALTER TABLE summary_nodes ADD COLUMN event_earliest_at REAL",
               "ALTER TABLE summary_nodes ADD COLUMN event_latest_at REAL",
               "ALTER TABLE summary_nodes ADD COLUMN event_span_state TEXT",
               "CREATE INDEX idx_nodes_session_event_latest ON summary_nodes(session_id, event_latest_at)")
    _check_replica(tmp_path, replica, 2, V2_DIGEST)


def test_cloud_copy_accepts_version_3_replica(tmp_path, monkeypatch):
    replica = _replica(tmp_path, monkeypatch, 3, V3_DIGEST)
    assert copies.query(replica.copy / "lcm.db", "SELECT event_span_state FROM summary_nodes") == [("exact",)]
    assert json.loads(replica.manifest.read_bytes())["stamp"]["contract"] == {"version": 3, "digest": V3_DIGEST}
    _check_replica(tmp_path, replica, 3, V3_DIGEST)
