"""Previous releases can write a store with the index. The current reader catches up their inserts."""
from contextlib import closing

import pytest

from hermes_lcm import db_bootstrap as boot
from hermes_lcm.store import MessageStore
from tests.compat.helpers import run_old
from tests.test_recall_trigram_index import FACTS, complete, fill

pytestmark = pytest.mark.skipif(not boot.trigram_supported(), reason="needs FTS5 secure-delete to create the index")

PINS = {
    "v0.34.3": "cb808c27c740b1c6444316dcca2702ec13372917",
    "v0.35.0-rc3": "54e43b8b1b9f5954de6bee78ed40714229873d5c",
}
OLD_WRITER = r'''
from hermes_lcm import db_bootstrap as boot, tools
engine = LCMEngine(config=LCMConfig(database_path=db, embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=home)
try:
    store = engine._store
    engine.on_session_start("old", platform="cli", context_length=200_000, conversation_id="conv")
    has = bool(store.connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'messages_fts_tri'").fetchone())
    ids = store.append_batch("old", [{"role": "user", "content": text, "timestamp": 5.0} for text in
                                     ("旧版本写的消息", "旧版本以后修改", "旧版本以后删除", "written by the old release")], [9] * 4,
                             conversation_id="conv")
    store.connection.execute("UPDATE messages SET content = '旧版本修改过了' WHERE store_id = ?", (ids[1],))
    store.connection.execute("DELETE FROM messages WHERE store_id = ?", (ids[2],))
    store.connection.commit()
    found = json.loads(tools.lcm_recall({"query": "旧版本写的"}, engine=engine))
    english = json.loads(tools.lcm_recall({"query": "old release"}, engine=engine))
    assert store.connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    print(json.dumps({"ids": ids, "had_index": has, "found": [hit.get("store_id") for hit in found["hits"]],
                      "english": [hit.get("store_id") for hit in english["hits"]]}))
finally:
    engine.shutdown()
'''


@pytest.mark.parametrize("release", PINS)
def test_older_release_writes_a_store_with_the_index(tmp_path, old_tree, host_root, release):
    path = tmp_path / "lcm.db"
    with closing(MessageStore(path)) as store:
        fill(store, *FACTS.values())
        assert store._catch_up_for_search() and complete(store.connection)
    report = run_old(old_tree(release, PINS), tmp_path, host_root, OLD_WRITER)
    assert report["had_index"] and report["ids"][0] in report["found"] and report["ids"][3] in report["english"]
    with closing(MessageStore(path)) as store:
        boot.join_background_stem_backfills(30)
        assert store._catch_up_for_search() and complete(store.connection)
        hits = store.search("旧版本修改过了", allow_operators=True, stemmed=True, sort="relevance")
        assert hits[0]["store_id"] == report["ids"][1] and store._last_fts_index == "trigram"


@pytest.mark.parametrize("release", PINS)
def test_store_of_an_older_release_gets_the_index(tmp_path, old_tree, host_root, release):
    report = run_old(old_tree(release, PINS), tmp_path, host_root, OLD_WRITER)
    assert not report["had_index"]
    with closing(MessageStore(tmp_path / "lcm.db")) as store:
        boot.join_background_stem_backfills(30)
        assert store._catch_up_for_search() and complete(store.connection)
        assert store.search("旧版本写的", allow_operators=True, stemmed=True, sort="relevance")[0]["store_id"] == report["ids"][0]
