"""The trigram index: lcm_recall finds words inside Chinese, Japanese, Korean, Thai and Arabic messages."""
import json
import random
import re
import sqlite3
import threading
from contextlib import closing

import pytest

from hermes_lcm import command, db_bootstrap as boot
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.mcp_reader import StoreReader
from hermes_lcm.search_query import trigram_terms
from hermes_lcm.store import MessageStore, build_message_trigram_fts_spec

pytestmark = pytest.mark.skipif(not boot.trigram_supported(), reason="needs FTS5 secure-delete to create the index")

FACTS = {
    "zh": "上周二我们重启了旧服务器。",
    "ja": "先週の火曜日に古いサーバーを再起動しました。",
    "ko": "지난주 화요일에 오래된 서버를 재시작했습니다.",
    "th": "เมื่อวันอังคารเรารีสตาร์ทเซิร์ฟเวอร์เก่า",
    "ar": "أعدنا تشغيل الخادم القديم يوم الثلاثاء.",
    "en": "We restarted the old server on Tuesday.",
}
NOISE = ["今天天气很好，我们去公园散步。", "明日は会議があります。", "내일은 비가 온다고 합니다.", "พรุ่งนี้ฝนจะตก", "الطقس جميل اليوم.",
         "The weather was fine.", "Погода была хорошая."]
WANTED = 10  # of the 13 texts above, the ones in the index's scripts


@pytest.fixture
def engine(tmp_path):
    engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db")), hermes_home=str(tmp_path / "home"))
    engine.on_session_start("now", platform="telegram", conversation_id="chat-now", context_length=200_000)
    yield engine
    engine.shutdown()


ASK = {"allow_operators": True, "stemmed": True, "sort": "relevance"}


def fill(store, *texts):
    rows = [{"role": "user", "content": text, "timestamp": 1_750_000_000 + i} for i, text in enumerate(texts)]
    result = store.append_batch("earlier", rows, [20] * len(rows), conversation_id="chat-earlier")
    if len(rows) > 300 and store._trigram_usable:
        store._index_after_turn()
        boot.join_background_stem_backfills(20)
    return result


def recall(engine, query, **args):
    answer = json.loads(engine.handle_tool_call("lcm_recall", {"query": query, **args}))
    return [re.sub(">>>|<<<", "", hit["snippet"]) for hit in answer["hits"]], answer["provenance"]["fts_index"]


def indexed(conn):
    return [row[0] for row in conn.execute("SELECT id FROM messages_fts_tri_docsize ORDER BY id")]


def complete(conn):
    """Every wanted message is in the index once, with its present text, and nothing else is."""
    assert indexed(conn) == [row[0] for row in conn.execute("SELECT store_id FROM messages_tri_text ORDER BY store_id")]
    conn.execute("INSERT INTO messages_fts_tri(messages_fts_tri, rank) VALUES('integrity-check', 1)")
    conn.commit()
    return boot._stem_metadata(conn, "fts_tri_state") == "ready"


@pytest.mark.parametrize(("fact", "question"), [
    ("zh", "什么时候重启服务器的？"), ("zh", "服务器"), ("zh", "重启"),
    ("ja", "サーバーをいつ再起動しましたか？"), ("ja", "再起動"),
    ("ko", "서버는 언제 재시작했나요?"), ("ko", "서버"),
    ("th", "รีสตาร์ทเซิร์ฟเวอร์เมื่อไหร่"),
    ("ar", "متى أعدتم تشغيل الخادم؟"),
    ("zh", "Kubernetes 重启"),           # the name stands only in the question
    ("en", "server 是什么时候重启的？"),   # the fact is English: the word index finds it
])
def test_recall_finds_the_message(engine, fact, question):
    others = [text for key, text in FACTS.items() if key != fact and not (fact == "zh" and key == "ja")
              and not (fact == "ja" and key == "zh") and not (fact == "en" and key == "zh")]
    fill(engine._store, *NOISE, *others, FACTS[fact])
    hits, index = recall(engine, question)
    assert hits[0] == FACTS[fact] and index == "trigram"


def test_a_word_of_two_characters_is_found_at_the_very_end_of_a_message(engine):
    fill(engine._store, *NOISE, "请马上重启")
    assert recall(engine, "重启")[0] == ["请马上重启"]


def test_a_word_of_one_character_is_found_at_the_very_end_of_a_message(engine):
    fill(engine._store, *NOISE, "我想养一只猫")
    assert recall(engine, "猫")[0] == ["我想养一只猫"]


def test_words_of_both_scripts_are_asked_of_both_indexes(engine):
    fill(engine._store, *NOISE, "Grafana runs on port 3000.", "监控面板在第二台机器上。")
    hits, index = recall(engine, "Grafana 监控面板")
    assert set(hits[:2]) == {"Grafana runs on port 3000.", "监控面板在第二台机器上。"} and index == "trigram"


@pytest.mark.parametrize("question", ["When did we restart the server?", "Когда перезапускали сервер?", "naïve café", "ERR_42"])
def test_other_questions_never_reach_the_index(engine, monkeypatch, question):
    assert trigram_terms(question) == ([], [], [])
    fill(engine._store, *NOISE, *FACTS.values())
    statements = []
    monkeypatch.setattr(MessageStore, "_best_by_pieces", lambda *a: pytest.fail("asked the trigram index"))
    engine._store.connection.set_trace_callback(statements.append)
    assert recall(engine, question)[1] != "trigram" and not any("messages_fts_tri" in sql for sql in statements)


def test_only_messages_in_these_scripts_are_indexed_and_changes_follow(tmp_path):
    with closing(MessageStore(tmp_path / "lcm.db")) as store:
        ids = fill(store, *NOISE, *FACTS.values())
        conn = store.connection
        assert store.search("重启", **ASK)
        assert len(indexed(conn)) == WANTED and complete(conn)
        with store.atomic():
            conn.execute("UPDATE messages SET content = 'now English' WHERE store_id = ?", (ids[0],))
            conn.execute("UPDATE messages SET content = '现在是中文' WHERE store_id = ?", (ids[5],))
            conn.execute("UPDATE messages SET content = '第二次修改' WHERE store_id = ?", (ids[5],))
            conn.execute("UPDATE messages SET content = NULL WHERE store_id = ?", (ids[1],))
            conn.execute("DELETE FROM messages WHERE store_id IN (?, ?)", (ids[2], ids[6]))
        assert len(indexed(conn)) == WANTED - 2 and complete(conn)


def test_an_older_store_is_filled_in_the_background_and_answers_meanwhile_as_before(tmp_path, monkeypatch):
    path = tmp_path / "lcm.db"
    with monkeypatch.context() as before:
        before.setattr("hermes_lcm.store.ensure_message_trigram_fts", lambda *a: None)
        with closing(MessageStore(path)) as store:
            fill(store, *(NOISE + list(FACTS.values())) * 200)
    monkeypatch.setattr(boot, "dispatch_background_stem_backfill", lambda *a: None)
    with closing(MessageStore(path)) as store:
        conn, spec = store.connection, build_message_trigram_fts_spec()
        assert boot._stem_metadata(conn, "fts_tri_state") == "backfilling" and indexed(conn) == []

        def ask():
            return store.search("重启", allow_operators=True, stemmed=True, sort="relevance", limit=5)

        assert ask() and store._last_fts_index == "plain"
        assert "backfilling, 0 messages so far" in boot.stem_index_status(conn)

        def stop(_):
            raise RuntimeError("stopped after one page")

        with monkeypatch.context() as broken:
            broken.setattr(boot.time, "sleep", stop)
            boot._run_stem_backfill(str(path), spec, "one")
        assert 0 < len(indexed(conn)) < 200 * WANTED and boot._stem_metadata(conn, "fts_tri_state") == "backfilling"
        fill(store, "补充的中文消息", "another English one")
        with store.atomic():
            conn.execute("DELETE FROM messages WHERE store_id IN (1, 2000)")
        boot._run_stem_backfill(str(path), spec, "two")
        assert complete(conn) and boot.stem_index_status(conn) == "ready"
        assert ask() and store._last_fts_index == "trigram"


def test_a_long_english_tail_is_scanned_once_and_never_indexed(tmp_path, monkeypatch):
    with closing(MessageStore(tmp_path / "lcm.db")) as store:
        fill(store, *["An English message."] * 3500)
        assert complete(store.connection) and not indexed(store.connection)
        assert not boot.trigram_tail(store.connection)
        monkeypatch.setattr(boot, "_schedule_index", lambda *a: pytest.fail("scheduled a settled store"))
        store._index_after_turn()
        with closing(MessageStore(store.db_path)) as reopened:
            assert not ids(reopened, "猫")


def test_a_ready_store_sets_up_only_temporary_objects_on_the_opening_connection(tmp_path):
    path = tmp_path / "lcm.db"
    with closing(MessageStore(path)) as store:
        fill(store, *FACTS.values())
    with closing(sqlite3.connect(path)) as conn:
        statements = []
        conn.set_trace_callback(statements.append)
        assert boot.ensure_message_trigram_fts(conn, build_message_trigram_fts_spec())
        assert all(sql.lstrip().upper().startswith(("SELECT", "PRAGMA", "CREATE TEMP ")) for sql in statements)


def test_only_search_and_turn_end_catch_up_inserts(engine):
    store = engine._store
    rows = fill(store, *["今天的通知"] * 200)
    assert not indexed(store.connection)
    assert ids(store, "今天的通知") and indexed(store.connection) == rows
    fill(store, "明天的通知")
    engine.note_turn_complete()
    boot.join_background_stem_backfills(10)
    assert complete(store.connection)


@pytest.mark.parametrize("journal", ["delete", "wal"])
@pytest.mark.parametrize("operation", ["delete", "change", "cleanup", "forget"])
def test_removed_words_leave_no_extra_bytes(tmp_path, journal, operation):
    from types import SimpleNamespace
    from hermes_lcm.dag import SummaryDAG
    from hermes_lcm.lifecycle_state import LifecycleStateStore
    path = tmp_path / "lcm.db"
    store = MessageStore(path)
    if operation == "cleanup":
        with closing(SummaryDAG(path)), closing(LifecycleStateStore(path)):
            pass
    conn = store.connection
    boot.join_background_integrity_scans(10)
    assert conn.execute(f"PRAGMA journal_mode={journal}").fetchone()[0] == journal
    # a!b crosses a word boundary. The three-letter words have postings in both kinds of index.
    terms = [term.encode() for term in ("a!b", "qzx", "斑鸠岛")]
    fill(store, *["今天天气不错"] * 199)
    store.append("gone", {"role": "user", "content": "a!b qzx 斑鸠岛"})
    assert ids(store, "斑鸠岛")
    fill(store, *["今天的通知"] * 200)
    assert ids(store, "斑鸠岛") and complete(conn)

    def postings(index, term):
        return sum(block.count(term) for block, in conn.execute(f"SELECT block FROM {index}_data") if block)

    assert all(postings("messages_fts_tri", term) for term in terms)
    if journal == "wal":
        assert path.with_name(path.name + "-wal").stat().st_size
    if operation == "cleanup":
        command._delete_clean_candidates_atomically(SimpleNamespace(_store=store), {"gone"})
    elif operation == "forget":
        store.delete_session_messages("gone")
    else:
        with store.atomic():
            sql = "DELETE FROM messages" if operation == "delete" else "UPDATE messages SET content='明天的通知'"
            conn.execute(sql + " WHERE session_id='gone'")
    assert not ids(store, "斑鸠岛") and complete(conn)
    assert not any(postings("messages_fts_tri", term) for term in terms), "deleted postings"
    allowed = [sum(postings(index, term) for index in ("messages_fts", "messages_fts_stem")) for term in terms]
    if journal == "wal":
        wal = path.with_name(path.name + "-wal")
        assert wal.exists()
        assert not any(term in wal.read_bytes() for term in terms), "old WAL frames"
        assert conn.execute("PRAGMA journal_size_limit").fetchone()[0] == 67_108_864
        # The raw log and the database image visible to another connection are separate checks.
        image = conn.serialize()
        assert [image.count(term) for term in terms] == allowed
    store.close()
    closed = path.read_bytes()
    assert [closed.count(term) for term in terms] == allowed


def test_sqlite_without_trigram_stores_and_searches_as_before(tmp_path, monkeypatch, caplog):
    path = tmp_path / "lcm.db"
    with closing(MessageStore(path)) as store:  # a newer SQLite made the index
        fill(store, *FACTS.values())
    with monkeypatch.context() as old:
        old.setattr(boot, "trigram_supported", lambda: False)
        with closing(MessageStore(path)) as store:
            assert not store.connection.execute("SELECT 1 FROM sqlite_temp_master WHERE name LIKE 'msg_fts_tri%'").fetchone()
            assert not store.connection.execute("SELECT 1 FROM sqlite_master WHERE name LIKE 'msg_fts_tri%'").fetchone()
            fill(store, "没有这个分词器也能保存重启")
            assert store.search("重启", allow_operators=True, stemmed=True) and store._last_fts_index == "plain"
        with closing(MessageStore(tmp_path / "new.db")) as store:
            fill(store, *FACTS.values())
            assert not store.connection.execute("SELECT 1 FROM sqlite_master WHERE name LIKE '%fts_tri%'").fetchone()
    assert not [record for record in caplog.records if record.levelname == "WARNING"]
    with closing(MessageStore(path)) as store:  # and back
        boot.join_background_stem_backfills(10)
        assert store.search("分词器", allow_operators=True, stemmed=True) and store._last_fts_index == "trigram"


def test_a_broken_index_leaves_the_question_to_the_scan(engine, caplog):
    fill(engine._store, *FACTS.values())
    engine._store.connection.execute("DELETE FROM messages_fts_tri_data")
    engine._store.connection.commit()
    hits, index = recall(engine, "重启")
    assert hits == [FACTS["zh"]] and index == "plain"


def test_repair_builds_the_index_anew(engine):
    fill(engine._store, *FACTS.values())
    conn = engine._store.connection
    conn.execute("INSERT INTO messages_fts_tri(messages_fts_tri) VALUES('delete-all')")
    conn.commit()
    command._doctor_repair_apply_text(engine)
    boot.join_background_stem_backfills(10)
    assert complete(conn)


def test_repair_during_stem_backfill_keeps_the_reset(engine, monkeypatch):
    store = engine._store
    fill(store, *["servers running"] * 2001)
    paused, resume = threading.Event(), threading.Event()
    sleep, join = boot.time.sleep, boot.join_background_stem_backfills

    def after_page(seconds):
        if threading.current_thread().name == "_run_stem_backfill" and not paused.is_set():
            paused.set()
            resume.wait(10)
        else:
            sleep(seconds)

    def finish_worker(*args):
        if paused.is_set():
            resume.set()
        join(*args)

    monkeypatch.setattr(boot.time, "sleep", after_page)
    monkeypatch.setattr(boot, "join_background_stem_backfills", finish_worker)
    try:
        assert "status: ok" in command._doctor_repair_apply_text(engine)
        assert paused.wait(5)
        assert "status: ok" in command._doctor_repair_apply_text(engine)
    finally:
        finish_worker(10)
    assert store._stem_state() == "ready"
    assert ids(store, "server", limit=1)


def test_repair_restores_deletions_on_the_same_handle(engine):
    store = engine._store
    first, second = fill(store, "昨日的消息", "今天的通知")
    assert ids(store, "昨日的消息") == [first]
    conn = store.connection
    with conn:
        conn.execute("DELETE FROM messages_fts_tri_data")
    with store.atomic():
        conn.execute("DELETE FROM messages WHERE store_id=?", (first,))
    assert not store._trigram_usable
    assert "status: ok" in command._doctor_repair_apply_text(engine)
    boot.join_background_stem_backfills(10)
    assert indexed(conn) == [second]
    with store.atomic():
        conn.execute("DELETE FROM messages WHERE store_id=?", (second,))
    assert not indexed(conn) and store.db_identity not in boot._failed_trigrams
    assert not conn.execute("SELECT rowid FROM messages_fts_tri WHERE messages_fts_tri MATCH '今天的通知'").fetchall()


def test_grep_keeps_its_own_way(engine):
    fill(engine._store, *FACTS.values())
    engine._store.connection.execute("UPDATE metadata SET value = 'ready' WHERE key = 'fts_tri_state'")
    answer = json.loads(engine.handle_tool_call("lcm_grep", {"query": "重启", "session_scope": "all"}))
    assert [hit["store_id"] for hit in answer["results"]] == [1] and engine._store._last_fts_index == "plain"


def test_a_very_long_question_is_answered_by_the_index(engine):
    fill(engine._store, *FACTS.values())
    long = "".join(chr(0x4E00 + i * 7 % 20000) for i in range(3000)) + "什么时候重启服务器"
    hits, index = recall(engine, long)
    assert FACTS["zh"] in hits and index == "trigram"


def test_a_long_question_is_asked_with_its_rarest_pieces(engine):
    common = "".join(chr(0x4E00 + i) for i in range(80))
    fill(engine._store, *[common] * 5, "旧服务器在地下室")
    pieces = trigram_terms(f"{common}旧服务器在地下室")[0]
    assert engine._store._catch_up_for_search()
    asked = engine._store._rarest_pieces(pieces)
    assert asked[:6] == ["旧服务", "服务器", "务器在", "器在地", "在地下", "地下室"] and len(asked) == 48
    assert common[-2:] + "旧" not in asked  # no message holds it


def test_the_parts_of_a_question():
    assert trigram_terms("重启 OR 服务器 OR Kubernetes") == (["服务器", "Kubernetes"], ["重启", "服务", "务器"], ["Kubernetes"])
    assert trigram_terms("用Docker部署") == (["用Do", "Doc", "ock", "cke", "ker", "er部", "r部署"], ["部署"], ["Docker"])
    assert trigram_terms("猫") == ([], ["猫"], [])
    assert trigram_terms('"旧服务器"') == (["旧服务器"], [], [])
    assert trigram_terms("재시작했나요") == (["재시작", "시작했", "작했나", "했나요"], ["재시", "시작", "작했", "했나", "나요"], [])
    assert trigram_terms("しました")[1] == []  # two hiragana are an ending, not a word
    assert trigram_terms("PR OR 进度 OR 3月 OR 5") == ([], ["PR", "进度", "3月", "5"], ["PR", "5"])
    assert trigram_terms('"error 500" OR 出现 OR NOT') == (["error 500", "NOT"], ["出现"], ['"error 500"', '"NOT"'])
    assert trigram_terms("ＡＰＩ OR 密钥") == (["ＡＰＩ"], ["密钥"], [])  # the word index would scan every message
    assert trigram_terms(" OR ".join([f"词{i}" for i in range(257)])) == ([], [], [])  # the scan says what it skips


@pytest.mark.parametrize(("question", "text", "other"), [
    ("PR 进度", "PR已经合并了", "工作进度正常"),
    ("T恤 价格", "T恤要八十块", "鞋子价格是三百"),
    ("3月 大阪", "3月去看樱花", "大阪下雨了"),
    ("AI 비용", "이번 달 AI요금은 삼만원입니다", "수리 비용 이만원"),
    ("หมอ ยา", "กินยาแล้ว", "หมอมาแล้ว"),
    ("رقم الغرفة ٤٢", "الاجتماع في رواق ٤٢، صباحا", "رقم الغرفة ١٧"),
    ("متى مات أب سامي", "توفي أب جارنا", "كتب سامي رسالة"),
])
def test_a_short_word_of_the_question_counts_too(engine, question, text, other):
    fill(engine._store, text, *[other] * 3)
    hits, index = recall(engine, question)
    assert text in hits and other in hits and index == "trigram"


def test_a_short_word_between_spaces_is_not_the_beginning_of_another(engine):
    fill(engine._store, "PR已经合并了", "price很高，不买", "Pre-order已经开始")
    assert [hit["store_id"] for hit in engine._store.search("PR OR 猫", **ASK)] == [1]


@pytest.fixture
def many(engine):
    """小明 is followed by 250 characters, twice each, and at last by one that stands there only once."""
    fill(engine._store, *[f"小明{chr(0x5000 + i)}了{j}" for i in range(250) for j in range(2)], "小明辞职了，下周走")
    return engine


@pytest.fixture(params=["index", "scan"])
def way(request, monkeypatch):
    """Both ways to find the pieces of a question, each forced for every question, have to give the same answers."""
    monkeypatch.setattr(MessageStore, "_index_is_quicker", lambda *a: request.param == "index")
    return {"index": "trigram", "scan": "plain"}[request.param]


def ids(store, query, **args):
    return [hit["store_id"] for hit in store.search(query, **{**ASK, **args})]


def test_every_continuation_of_a_word_is_found(many, way):
    late = {"time_from": 1_750_000_490.0}
    assert ids(many._store, "小明", limit=600) == list(range(501, 0, -1)) and many._store._last_fts_index == way
    assert ids(many._store, "小明", **late) == list(range(501, 490, -1))
    assert ids(many._store, "小明", **late, time_to=1_750_000_495.0) == list(range(496, 490, -1))
    assert ids(many._store, "小明 OR 辞职", **late)[0] == 501
    assert many._store.search("辞职", **ASK, **late)[0]["snippet"] == "小明辞职了，下周走"


def test_a_message_with_both_words_comes_before_those_with_one(engine, way):
    """Each word counts once, however rare the character is that follows it."""
    fill(engine._store, "舅舅说体检改到周三", *[f"舅舅{chr(0x5000 + i)}来了" for i in range(300)], *[f"体检{chr(0x5000 + i)}好了" for i in range(300)])
    assert ids(engine._store, "舅舅 OR 体检")[0] == 1 and engine._store._last_fts_index == way


def test_both_ways_keep_every_filter(engine, way):
    store, base = engine._store, 1_750_000_000.0
    for n, (session, chat, source) in enumerate([("one", "c1", "telegram"), ("two", "c2", "discord")]):
        rows = [{"role": role, "content": f"服务器在大阪，PR{n}", "timestamp": base + 1000 * n} for role in ("user", "assistant")]
        store.append_batch(session, rows, [9] * 2, conversation_id=chat, source=source)
    store.connection.execute("UPDATE messages SET timestamp = observed_at")
    store.connection.commit()
    assert ids(store, "服务器") == [3, 1, 4, 2] and store._last_fts_index == way
    for args, wanted in [({"session_id": "one"}, [1, 2]), ({"exclude_session_ids": ["one"]}, [3, 4]), ({"conversation_id": "c1"}, [1, 2]),
                         ({"role": "assistant"}, [4, 2]), ({"source": "discord"}, [3, 4]), ({"time_from": base + 500}, [3, 4]),
                         ({"time_to": base + 500}, [1, 2]), ({"matching_names": ["nobody"]}, []), ({"limit": 1}, [3])]:
        assert ids(store, "服务器", **args) == wanted, args
        assert store._last_fts_index == way


def test_a_scan_knows_where_a_short_word_ends(engine, way):
    fill(engine._store, "小明在大阪", "大阪下雨", "PRINT 小", "PR 小", "أب جارنا", "أبواب البيت")
    assert ids(engine._store, "小明 OR 大阪") == [1, 2]
    assert ids(engine._store, "PR OR 辞") == [4]
    assert ids(engine._store, "pr OR 小") == [4, 3, 1]
    assert ids(engine._store, "أب") == [5] and engine._store._last_fts_index == way


@pytest.mark.parametrize("sort", ["relevance", "recency"])
def test_a_person_comes_before_newer_tool_lines(engine, way, sort):
    store = engine._store
    rows = [{"role": role, "content": "服务器在地下室", "timestamp": 1_750_000_000.0} for role in ["user", *["tool"] * 300]]
    store.append_batch("earlier", rows, [9] * len(rows))
    store.connection.execute("UPDATE messages SET timestamp = 1750000000" + (" + store_id" if sort == "relevance" else ""))
    store.connection.commit()
    store._index_after_turn()
    boot.join_background_stem_backfills(10)
    hits = store.search("服务器", **{**ASK, "sort": sort, "limit": 8})
    assert store._last_fts_index == way and [hit["role"] for hit in hits] == ["user", *["tool"] * 7]
    assert [hit["store_id"] for hit in hits[1:]] == list(range(301, 294, -1))


def test_more_than_5000_messages_with_the_same_words(engine, way, monkeypatch):
    monkeypatch.setattr("hermes_lcm.store._SCAN_PAGE", 3)  # stands for 5,000: ten pages
    rows = [{"role": role, "content": "服务器", "timestamp": 1_750_000_000.0} for role in ["user", *["tool"] * 40]]
    engine._store.append_batch("earlier", rows, [9] * len(rows))
    fill(engine._store, "服务器在大阪", "大阪")
    assert ids(engine._store, "服务器 OR 大阪", limit=4) == [42, 43, 1, 41] and engine._store._last_fts_index == way
    fill(engine._store, *["服务器在大阪"] * 4, *["大阪的服务器很旧"] * 2, *["大阪"] * 5)
    assert ids(engine._store, "服务器 OR 大阪", limit=60)[:12] == [49, 48, 47, 46, 45, 44, 42, 54, 53, 52, 51, 50]
    assert len(ids(engine._store, "服务器 OR 大阪", limit=60)) == 54
    assert ids(engine._store, "服务器 OR 大阪", limit=3, sort="recency") == [54, 53, 52]


def test_a_message_that_says_the_word_often_is_not_lost_behind_500_newer_ones(engine, way):
    fill(engine._store, "小明，小明，小明！", *["小明"] * 600)
    assert ids(engine._store, "小明", limit=3) == [1, 601, 600] and engine._store._last_fts_index == way


def test_a_part_of_an_english_word_is_not_found_in_english_messages(engine, way):
    fill(engine._store, "myKubernetesCluster is down", "我们的myKubernetesCluster坏了")
    assert ids(engine._store, "Kubernetes OR 重启") == [2] and engine._store._last_fts_index == way


def test_the_index_is_asked_only_between_two_ids(many):
    assert many._store._messages_with_piece("小明", 10, 12) == [10, 11, 12]
    assert many._store._messages_with_piece("小明辞", 1, 500) == [] and many._store._messages_with_piece("小明辞", 1, 501) == [501]


def test_a_stored_copy_of_a_summary_stays_out(engine, way, monkeypatch):
    fill(engine._store, "服务器一", "服务器二")
    monkeypatch.setattr("hermes_lcm.store._could_be_head_copy", lambda role, content: "一" in content)
    monkeypatch.setattr("hermes_lcm.store.known_head_copy_ids", lambda *a: {1})
    assert ids(engine._store, "服务器") == [2] and engine._store._last_fts_index == way


def test_in_a_longer_question_a_rare_word_counts_more_than_a_common_one(engine, way):
    fill(engine._store, "大阪", *["天气"] * 5, "服务器和天气")
    assert ids(engine._store, "大阪 OR 天气 OR 服务器")[:3] == [7, 1, 6] and engine._store._last_fts_index == way


def test_short_words_alone_are_answered_exactly_as_by_the_character_scan(engine, way):
    """The same messages in the same order with the same scores and texts, whatever the filters."""
    store, dice = engine._store, random.Random(4)
    for n in range(8):
        rows = [{"role": role, "content": dice.choice(["", "{", "  ["]) + "".join(dice.choices("小明大阪天气猫，a", k=dice.choice([4, 30, 90]))),
                 "timestamp": 1_750_000_000.0 + dice.randrange(400)} for role in dice.choices(["user", "assistant", "tool"], k=60)]
        store.append_batch(f"s{n}", rows, [9] * 60, conversation_id=f"c{n % 3}")
    store.connection.execute("UPDATE messages SET timestamp = observed_at")
    store.connection.commit()
    store._index_after_turn()
    boot.join_background_stem_backfills(10)
    for question in ("小明", "猫", "小明 OR 大阪", "大阪 OR 天气 OR 小明", "明大 OR 猫 OR 气小", "狗"):
        for more in ({}, {"session_id": "s3"}, {"time_from": 1_750_000_200.0}, {"time_to": 1_750_000_050.0}, {"role": "tool"},
                     {"conversation_id": "c1"}, {"exclude_session_ids": ["s1", "s2"]}, {"sort": "recency"}):
            for limit in (3, 200):
                args = {**ASK, "limit": limit, "_include_like_excerpt": True, **more}
                store._trigram_usable = False
                before = store.search(question, **args)
                store._trigram_usable = True
                assert store.search(question, **args) == before, (question, more, limit)
                assert store._last_fts_index == way


def test_the_cheaper_way_answers(many, monkeypatch):
    """小明 stands in 501 places. One word costs 7 looks a message, a look counts as three places or, up to a few, as one."""
    store = many._store

    def way(messages, query="小明"):
        assert ids(store, query, time_from=1_750_000_501.0 - messages, limit=600)[-1] == 502 - messages or query != "小明"
        return store._last_fts_index

    assert (way(71), way(72), way(10, "辞职")) == ("plain", "trigram", "trigram")
    monkeypatch.setattr("hermes_lcm.store._FEW_LOOKS", 0)
    assert (way(23), way(24), way(10, "辞职")) == ("plain", "trigram", "trigram")
    assert ids(store, "小明") and store._last_fts_index == "trigram"


def test_the_range_of_a_question_is_counted_with_both_its_ends(many):
    late = {"time_from": 1_750_000_490.0}
    assert many._store._trigram_range(**late) == (491, 501, 11)
    assert many._store._trigram_range(**late, time_to=1_750_000_495.0) == (491, 496, 6)
    assert many._store._trigram_range(session_id="earlier")[2] == 501 and many._store._trigram_range() == (0, 501, 501)


def test_the_range_is_counted_in_the_time_indexes(many, monkeypatch):
    """No message is read for it. A chat's own message has both times in the range, and counts once."""
    many._store.append_batch("late", [{"role": "user", "content": "小明", "timestamp": boot.time.time()}] * 3, [9] * 3,
                             conversation_id="chat")
    many._store.connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_msg_conversation_observed ON messages(conversation_id, observed_at)")
    today, statements = {"time_from": boot.time.time() - 3600, "time_to": boot.time.time() + 3600}, []
    many._store.connection.set_trace_callback(statements.append)
    assert many._store._trigram_range(**today) == (502, 504, 3)
    counted = [sql for sql in statements if sql.lstrip().startswith("SELECT count(DISTINCT store_id)")]
    assert len(counted) == 1
    plan = " ".join(row[3] for row in many._store.connection.execute(f"EXPLAIN QUERY PLAN {counted[0]}"))
    assert "COVERING INDEX idx_msg_conversation_observed" in plan and "SCAN m" not in plan


def test_the_scan_reads_its_messages_in_packed_pages(many, monkeypatch):
    monkeypatch.setattr(MessageStore, "_index_is_quicker", lambda *a: False)
    monkeypatch.setattr("hermes_lcm.store._SCAN_PAGE", 100)
    statements = []
    many._store.connection.set_trace_callback(statements.append)
    assert len(ids(many._store, "小明", limit=600, session_id="earlier")) == 501
    assert len([sql for sql in statements if "json_group_array(json_array(store_id, timestamp, role, content" in sql]) == 6


@pytest.mark.parametrize("question", ["SQL 的 NOT NULL 约束", "ＡＰＩ 密钥"])
def test_no_part_of_a_question_falls_back_to_the_scan(engine, monkeypatch, caplog, question):
    fill(engine._store, "NOT NULL 约束要加在邮箱列，ＡＰＩ密钥放在保险箱", "天气很好")
    real = MessageStore._search_like
    monkeypatch.setattr(MessageStore, "_search_like", lambda *a, **k: real(*a, **k) if k["_pieces"].indexed else pytest.fail("read every message"))
    assert len(recall(engine, question)[0]) == 1
    assert not [record for record in caplog.records if "FTS message search failed" in record.message]


def test_both_halves_keep_the_filters_and_share_the_page(engine):
    store = engine._store
    for n, session in enumerate(("one", "two")):
        rows = [{"role": "user", "content": text, "timestamp": 1_750_000_000 + 1000 * n} for text in
                (f"服务器在大阪{n}", f"the server is in Osaka {n}", f"server 服务器 {n}")]
        store.append_batch(session, rows, [9] * 3, conversation_id="c")
    question = {"query": "server OR 服务器", "allow_operators": True, "stemmed": True, "sort": "relevance"}
    ids = [hit["store_id"] for hit in store.search(**question)]
    assert sorted(ids) == [1, 2, 3, 4, 5, 6] and set(ids[:2]) == {3, 6}  # named in both rankings: first
    assert ids[:4] == [hit["store_id"] for hit in store.search(**question, limit=4)]
    for narrow in ({"session_id": "two"}, {"exclude_session_ids": ["one"]}, {"time_from": 1_750_000_500.0}):
        assert sorted(hit["store_id"] for hit in store.search(**question, **narrow)) == [4, 5, 6]


def test_the_shown_text_is_the_messages_own(engine):
    text = "어제 오래된 서버를 지하실로 옮겼어"
    fill(engine._store, text, "비가 온다")
    for question in ("오래된 서버를 어디로 옮겼나요", "옮겼어"):
        hit = engine._store.search(question.replace(" ", " OR "), allow_operators=True, stemmed=True, sort="relevance")[0]
        assert hit["snippet"] == text


def test_the_shown_text_stands_around_the_rarest_piece(engine, way):
    text = "今天天气很好我们去公园散步" * 9 + "旧服务器在地下室" + "明天也许会下雨所以要带伞" * 9
    fill(engine._store, text, "天气很好", "天气很好")
    hit = engine._store.search("天气 OR 服务器", _include_like_excerpt=True, **ASK)[0]
    assert "旧服务器在地下室" in hit["snippet"] and len(hit["snippet"].strip(".")) > 80
    excerpt = hit["_like_excerpt"]
    assert text[excerpt["content_offset"]:].startswith(excerpt["snippet"]) and excerpt["snippet"] in hit["snippet"]


@pytest.mark.parametrize(("question", "text", "native"), [
    ("Postgres 密码", "Postgres数据库的密码是长颈鹿", "密码"), ("Grafana 비밀번호", "Grafana비밀번호는 기린이야", "비밀번호"),
    ("Docker 設定ファイル", "Docker用の設定ファイルは二階", "設定ファイル")])
def test_a_name_written_together_with_the_next_word_counts(engine, way, question, text, native):
    """The word index does not see the name there; both indexes together do."""
    name = question.split()[0]
    fill(engine._store, text, *[f"We upgraded {name} again, part {n}" for n in range(20)], *[f"{name} {n}: 天气 날씨" for n in range(20)],
         *[f"{native}{n}" for n in range(10)])
    hits = ids(engine._store, question.replace(" ", " OR "))
    assert hits[0] == 1 and len(hits) == 20 and engine._store._last_fts_index == way
    assert set(ids(engine._store, question.replace(" ", " OR "), limit=60)) == set(range(1, 52))


def test_the_place_in_each_ranking_counts(engine, way):
    fill(engine._store, "服务器", "服务器", "a server")
    assert ids(engine._store, "server OR 服务器") == [2, 3, 1]  # the first of either ranking before the second of one


def test_an_english_message_that_shares_only_the_name_is_found(engine, way):
    """Fifty messages share four pieces of the question with it, and one word is all that the right one has."""
    fill(engine._store, "Toyota failed the inspection", *[f"どうして車検に通らなかったの{n}" for n in range(50)])
    assert 1 in ids(engine._store, "Toyota OR どうして車検に通らなかったの", limit=8)[:2] and engine._store._last_fts_index == way


def test_a_word_of_another_script_is_found_in_its_other_forms(engine, way):
    fill(engine._store, "she visited 大阪", "visiting friends", "大阪城", "серверами", "nothing")
    assert set(ids(engine._store, "visit OR 大阪城")) == {1, 2, 3} and ids(engine._store, "сервер OR 猫咪") == [4]


def test_a_word_in_another_form_is_shown(engine, way):
    fill(engine._store, "nothing to see here. " * 20 + "She was visiting Osaka.")
    assert "visiting Osaka" in engine._store.search("visited OR 大阪", **ASK)[0]["snippet"]


def test_a_lone_digit_or_letter_counts_at_the_beginning_of_a_word(engine, way):
    fill(engine._store, "一共5台机器", "一共55台机器", "一共x5y台", "他在学C#", "Carl在学习", "二〇二六")
    assert ids(engine._store, "重做 OR 5") == [2, 1] and ids(engine._store, "〇 OR 重做") == [6]
    assert ids(engine._store, "C OR 教程") == [4] and engine._store._last_fts_index == way


def test_messages_of_another_day_between_two_ids_do_not_change_what_is_rare(engine, way):
    """An import lies between the first and the last message of the day, and holds a word more often than the day has messages."""
    rows = [{"role": "user", "content": "服务器和天气很好", "timestamp": 1_750_000_000.0}, *[{"role": "user", "content": f"天气很好{n}", "timestamp": 1_740_000_000.0} for n in range(300)],
            {"role": "user", "content": "服务器", "timestamp": 1_750_000_001.0}, *[{"role": "user", "content": f"天气很好{n}", "timestamp": 1_750_000_002.0} for n in range(20)]]
    engine._store.append_batch("earlier", rows, [9] * len(rows))
    engine.note_turn_complete()
    boot.join_background_stem_backfills(10)
    assert ids(engine._store, "服务器 OR 天气很好", time_from=1_750_000_000.0)[0] == 1 and engine._store._last_fts_index == way


def test_a_message_that_is_only_the_question_comes_first_among_equals(engine, way):
    rows = [{"role": role, "content": text, "timestamp": 1_750_000_000.0} for role, text in [("tool", "小明"), *[("tool", '{"a": "小明"}')] * 600]]
    engine._store.append_batch("earlier", rows, [9] * len(rows))
    engine._store.connection.execute("UPDATE messages SET timestamp = 1750000000")
    engine._store.connection.commit()
    engine.note_turn_complete()
    boot.join_background_stem_backfills(10)
    assert ids(engine._store, "小明", limit=3) == [1, 601, 600] and engine._store._last_fts_index == way


def test_a_text_that_is_no_text_leaves_the_question_to_the_old_search(engine, monkeypatch):
    fill(engine._store, "服务器在大阪", "bad")
    engine._store.connection.execute("UPDATE messages SET content = CAST(x'E69CFF' AS TEXT) WHERE store_id = 2")
    monkeypatch.setattr(MessageStore, "_index_is_quicker", lambda *a: False)
    assert ids(engine._store, "服务器") == [1]


def test_a_quoted_phrase_minds_no_comma_between_whole_words(engine):
    fill(engine._store, "الخادم، القديم في الطابق السفلي", "القديم ثم الخادم", "旧、服务器")
    assert trigram_terms('"الخادم القديم"')[2] == ['"الخادم القديم"'] and trigram_terms('"旧服务器"')[2] == []
    hits = engine._store.search('"الخادم القديم"', allow_operators=True, stemmed=True, sort="relevance")
    assert [hit["store_id"] for hit in hits] == [1]


def test_arabic_vowel_marks_keep_the_quoted_words_together(engine):
    fill(engine._store, "الخَادم، القديم في الطابق السفلي", "القديم ثم الخَادم")
    assert ids(engine._store, '"الخَادم القديم"') == [1]


def test_an_interrupted_question_is_not_answered_another_way(engine, monkeypatch):
    fill(engine._store, *FACTS.values())

    def interrupted(*args):
        error = sqlite3.OperationalError("interrupted")
        error.sqlite_errorcode = sqlite3.SQLITE_INTERRUPT
        raise error

    monkeypatch.setattr(MessageStore, "_best_by_pieces", interrupted)
    with pytest.raises(sqlite3.OperationalError, match="interrupted"):
        engine._store.search("重启", allow_operators=True, stemmed=True)


def test_an_index_emptied_during_the_question_is_not_trusted(engine, monkeypatch):
    fill(engine._store, *FACTS.values())
    states = iter(["ready", "backfilling"])
    monkeypatch.setattr(MessageStore, "_index_state", lambda self, key: next(states) if key == "fts_tri_state" else "ready")
    assert engine._store.search("重启", allow_operators=True, stemmed=True) and engine._store._last_fts_index == "plain"


def test_the_read_only_reader_uses_a_ready_index_only(engine):
    fill(engine._store, *FACTS.values())
    conn = engine._store.connection

    def index():
        reader = StoreReader(engine._config.database_path, engine._hermes_home, config=engine._config)
        with reader._open_call() as (reading, _):
            assert reading._store.search("重启", allow_operators=True, stemmed=True)[0]["store_id"] == 1
            return reading._store._last_fts_index

    assert index() == "plain"
    assert engine._store._catch_up_for_search()
    assert index() == "trigram"
    conn.execute("PRAGMA query_only=ON")  # as for the reads of a running engine: it stays on
    assert engine._store._piece_list("row") and conn.execute("PRAGMA query_only").fetchone()[0] == 1
    conn.execute("PRAGMA query_only=OFF")
    boot._stem_metadata(conn, "fts_tri_state", "backfilling")
    conn.commit()
    assert index() == "plain"


@pytest.fixture
def unfilled(tmp_path, monkeypatch):
    """A store from before the index: 350 Chinese messages, then 1,500 English ones."""
    path = tmp_path / "lcm.db"
    with monkeypatch.context() as before:
        before.setattr("hermes_lcm.store.ensure_message_trigram_fts", lambda *a: None)
        with closing(MessageStore(path)) as store:
            fill(store, *["中文消息"] * 350, *["English"] * 1500)
    with monkeypatch.context() as later:
        later.setattr(boot, "dispatch_background_stem_backfill", lambda *a: None)
        store = MessageStore(path)
    yield store
    store.close()


def test_filling_takes_small_pages_and_sees_a_message_appended_during_the_fill(unfilled, monkeypatch):
    conn, spec, pages = unfilled.connection, build_message_trigram_fts_spec(), []

    def pause(seconds):
        pages.append(int(boot._stem_metadata(conn, "fts_tri_through")))
        if len(pages) == 4:
            fill(unfilled, "新增消息")

    monkeypatch.setattr(boot.time, "sleep", pause)
    boot._run_stem_backfill(str(unfilled.db_path), spec, "")
    assert pages == list(range(100, 1851, 100))
    assert len(indexed(conn)) == 351 and complete(conn)


@pytest.mark.parametrize("page", [2, 4])
def test_a_repair_restarts_a_fill_from_the_first_page(unfilled, monkeypatch, page):
    conn, spec, seen = unfilled.connection, build_message_trigram_fts_spec(), []

    def pause(seconds):
        seen.append(len(indexed(conn)))
        if len(seen) == page:
            with unfilled.atomic():
                boot.drop_trigrams(conn)
                boot._create_stem_fts(conn, spec)
                boot._stem_metadata(conn, "fts_tri_state", "backfilling")

    monkeypatch.setattr(boot.time, "sleep", pause)
    boot._run_stem_backfill(str(unfilled.db_path), spec, "")
    assert seen[page] == 100 and complete(conn)


def test_an_older_writer_cannot_remove_the_live_writers_triggers(unfilled, monkeypatch):
    conn, spec = unfilled.connection, build_message_trigram_fts_spec()
    with closing(sqlite3.connect(unfilled.db_path)) as older, monkeypatch.context() as old:
        old.setattr(boot, "trigram_supported", lambda: False)
        assert not boot.ensure_message_trigram_fts(older, spec)
    boot._run_stem_backfill(str(unfilled.db_path), spec, "one")
    fill(unfilled, "触发器看到的消息")
    assert unfilled._catch_up_for_search()
    assert len(indexed(conn)) == 351 and complete(conn)


def test_a_full_disk_leaves_the_store_open_without_the_index(tmp_path, monkeypatch):
    create = boot._create_stem_fts

    def full(conn, spec):
        if spec.partial:
            raise sqlite3.OperationalError("database or disk is full")
        create(conn, spec)

    monkeypatch.setattr(boot, "_create_stem_fts", full)
    with closing(MessageStore(tmp_path / "lcm.db")) as store:
        fill(store, *FACTS.values())
        assert store.search("重启", allow_operators=True, stemmed=True)[0]["store_id"] == 1
        assert store._last_fts_index == "plain"


@pytest.mark.parametrize(("filters", "expected"), [
    ({}, {1, 2, 3}),
    ({"conversation_id": "chat-earlier"}, {1, 2}),
    ({"role": "user"}, {1, 3}),
    ({"exclude_session_ids": ["now"]}, {1, 2}),
    ({"role": "user", "conversation_id": "chat-earlier", "exclude_session_ids": ["now"]}, {1}),
])
def test_question_in_a_date_range_keeps_matching_messages(engine, way, filters, expected):
    store = engine._store
    start = 1_750_000_000
    for session, role, offset in [("earlier", "user", 0), ("earlier", "assistant", 1), ("now", "user", 2),
                                  ("earlier", "user", -1), ("earlier", "user", 3)]:
        row = {"role": role, "content": f"{FACTS['zh']} {offset}", "timestamp": start + offset}
        store.append_batch(session, [row], [20], conversation_id="chat-" + session)
    # The host dates are in the past. The rows were all written today.
    assert set(ids(store, "什么时候重启服务器的？", time_from=start, time_to=start + 2, **filters)) == expected
    assert store._last_fts_index == way


def test_recall_in_a_date_range_excludes_the_running_chat(engine):
    start = 1_750_000_000
    target, _ = fill(engine._store, FACTS["zh"], "昨天重启服务器。")
    engine._store.append("now", {"role": "user", "content": "今晚重启服务器。", "timestamp": start})
    args = {"query": "什么时候重启服务器的？", "time_from": start, "time_to": start, "exclude_current_session": True}
    answer = json.loads(engine.handle_tool_call("lcm_recall", args))
    assert [hit["store_id"] for hit in answer["hits"]] == [target]
    # The standalone reader has no running session. Supply its id explicitly.
    reader = StoreReader(engine._config.database_path, engine._hermes_home, config=engine._config)
    text, error = reader.call("lcm_recall", {**args, "exclude_session_ids": ["now"]})
    assert not error
    answer = json.loads(text)
    assert [hit["store_id"] for hit in answer.get("result", answer)["hits"]] == [target]


def test_only_the_writer_has_the_two_change_triggers(tmp_path):
    path = tmp_path / "lcm.db"
    with closing(MessageStore(path)) as store, closing(sqlite3.connect(path)) as other:
        assert not other.execute("SELECT name FROM sqlite_master WHERE name LIKE 'msg_fts_tri_%'").fetchall()
        assert set(store.connection.execute("SELECT name FROM sqlite_temp_master WHERE name LIKE 'msg_fts_tri_%'")) == {
            ("msg_fts_tri_delete",), ("msg_fts_tri_update",)}


def test_a_damaged_index_cannot_abort_a_message_transaction(tmp_path, caplog):
    path = tmp_path / "lcm.db"
    with closing(MessageStore(path)) as store:
        conn = store.connection
        first, second = fill(store, "昨日的消息", "要删除的消息")
        assert store._catch_up_for_search()
        conn.execute("DELETE FROM messages_fts_tri_data")
        conn.commit()
        third, = fill(store, "新增的消息")
        with store.atomic():
            conn.execute("UPDATE messages SET content='修改的消息' WHERE store_id=?", (first,))
            conn.execute("DELETE FROM messages WHERE store_id=?", (second,))
        conn.execute("DELETE FROM messages")
        conn.rollback()
        assert conn.execute("SELECT store_id, content FROM messages ORDER BY store_id").fetchall() == [
            (first, "修改的消息"), (third, "新增的消息")]
        assert len([r for r in caplog.records if "trigram" in r.message.lower()]) == 1
    # A fresh process can repair the index. Other handles here must leave it alone.
    with closing(MessageStore(path)) as other:
        assert not other._trigram_usable
    boot._failed_trigrams.discard(str(path.resolve()))
    with closing(MessageStore(path)) as repaired:
        boot.join_background_stem_backfills(10)
        assert complete(repaired.connection)


def test_an_outdated_hit_is_not_shown_even_before_reopening(tmp_path, monkeypatch):
    path = tmp_path / "lcm.db"
    monkeypatch.setattr(MessageStore, "_index_is_quicker", lambda *a: True)
    with closing(MessageStore(path)) as store:
        fill(store, "昨日的消息", "昨日的消息")
        assert len(ids(store, "昨日的消息")) == 2
        with closing(sqlite3.connect(path)) as old, old:
            old.execute("UPDATE messages SET content='今天的通知' WHERE store_id=1")
            old.execute("DELETE FROM messages WHERE store_id=2")
        assert not ids(store, "昨日的消息")
    with closing(MessageStore(path)) as store:
        boot.join_background_stem_backfills(10)
        # An older writer cannot tell us the old text. A stale posting must still never supply a hit.
        assert not ids(store, "昨日的消息")


def test_an_outdated_hit_leaves_room_for_the_older_match(engine, monkeypatch):
    store = engine._store
    monkeypatch.setattr(MessageStore, "_index_is_quicker", lambda *a: True)
    older, newer = fill(store, "昨日的消息", "昨日的消息")
    assert ids(store, "昨日的消息", limit=1) == [newer]
    with closing(sqlite3.connect(store.db_path)) as old, old:
        old.execute("UPDATE messages SET content='今天的通知' WHERE store_id=?", (newer,))
    assert ids(store, "昨日的消息", limit=1) == [older]


@pytest.mark.parametrize("prefix", ["", "mcp_lcm-x_"])
@pytest.mark.parametrize("question", ["钥匙", "备用钥匙在哪里"])
def test_old_answers_leave_room_for_the_message(engine, way, prefix, question):
    store = engine._store
    fact = "备用钥匙在大门旁边"
    fill(store, fact)
    for count in (60, 180):
        answer = {"query": question, "hits": [{"snippet": question}]}
        rows = [{"role": "tool", "tool_name": prefix + name, "tool_call_id": f"{count}-{i}-{name}",
                 "content": json.dumps({**answer, "n": i}, ensure_ascii=False)}
                for i in range(count // 2) for name in ("lcm_recall", "lcm_grep")]
        store.append_batch("earlier", rows, [20] * len(rows), conversation_id="chat-earlier")
        hits, index = recall(engine, question)
        assert index == way
        assert hits[0] == fact and len(hits) == 8
        assert ids(store, question, limit=8)[0] == 1
        tools = store.search(question, **ASK, role="tool", limit=8)
        assert len(tools) == 8 and all(hit["role"] == "tool" for hit in tools)
        args = {"query": "钥匙", "role": "tool", "session_scope": "all"}
        grep = json.loads(engine.handle_tool_call("lcm_grep", args))
        assert len(grep["results"]) == 10 and all(hit["store_id"] != 1 for hit in grep["results"])


def test_a_failed_edit_is_rebuilt_from_the_messages(engine, monkeypatch):
    store = engine._store
    fill(store, "昨日的消息")
    assert ids(store, "昨日的消息")
    conn = store.connection

    # Fail the change to the index. The edit itself has already committed.
    def deny_once(action, table, *_):
        if action == sqlite3.SQLITE_INSERT and table == "messages_fts_tri":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    with store._write_lock:
        conn.set_authorizer(deny_once)
        try:
            with store.atomic():
                conn.execute("UPDATE messages SET content='今天的通知'")
        finally:
            conn.set_authorizer(None)
        assert boot._stem_metadata(conn, "fts_tri_state") == "reset"
    boot.join_background_stem_backfills(10)
    assert complete(conn) and ids(store, "今天的通知") == [1]


def test_busy_setup_tries_again_on_the_next_open(tmp_path):
    path = tmp_path / "busy.db"
    with closing(MessageStore(path)) as store, closing(sqlite3.connect(path, timeout=1)) as other:
        with store.atomic():
            boot.drop_trigrams(store.connection)
        statements = []
        other.set_trace_callback(statements.append)
        with store.atomic(immediate=True):
            assert not boot.ensure_message_trigram_fts(other, build_message_trigram_fts_spec())
        assert "PRAGMA busy_timeout=50" in statements
        assert other.execute("PRAGMA busy_timeout").fetchone() == (1000,)
        assert boot.ensure_message_trigram_fts(other, build_message_trigram_fts_spec())


def test_short_english_tails_do_not_start_a_worker_or_move_the_mark(engine, monkeypatch):
    store = engine._store
    with monkeypatch.context() as quiet:
        quiet.setattr(boot, "_schedule_index", lambda *a: pytest.fail("worker for a short English tail"))
        for i in range(63):
            fill(store, f"English message {i}")
            engine.note_turn_complete()
        assert not boot._stem_metadata(store.connection, "fts_tri_through")
    fill(store, "Once more")
    engine.note_turn_complete()
    boot.join_background_stem_backfills(10)
    assert boot._stem_metadata(store.connection, "fts_tri_through") == "64"
    fill(store, "钥匙")
    assert ids(store, "钥匙") == [65]


def test_twenty_questions_respect_the_same_chat_boundaries_as_words_and_scan(engine, monkeypatch):
    questions = [
        "备用钥匙", "大门旁边", "旧服务器", "上周二",
        "サーバー", "火曜日", "再起動", "会議室",
        "재시작", "화요일", "오래된", "서버를",
        "รีสตาร์ท", "เมื่อวัน", "อังคาร", "เซิร์ฟเวอร์",
        "تشغيل", "الخادم", "القديم", "الثلاثاء",
    ]
    store, start = engine._store, 1_750_000_000
    monkeypatch.setattr(MessageStore, "_index_is_quicker", lambda *a: True)
    chats = [("now", "chat-now", "telegram"), ("bob", "chat-bob", "telegram"),
             ("group", "shared", "discord"), ("excluded", "chat-bob", "telegram"),
             ("forgotten", "shared", "discord"), ("group/agent:helper", "shared", "cli")]
    for n, (session, chat, source) in enumerate(chats):
        rows = [dict(role=role, timestamp=start + n, content=f"witness {session} {role} " + " ".join(questions))
                for role in ("user", "assistant", "tool")]
        store.append_batch(session, rows, [90] * len(rows), source=source, conversation_id=chat)
    assert store._catch_up_for_search()
    store.delete_session_messages("forgotten")
    excluded = ["excluded"]
    bounds = {"time_from": start + 1, "time_to": start + 2}
    common = [{"exclude_session_ids": excluded}, {"exclude_current_session": True},
              {"time_from": start + 2}, {"time_to": start + 1}, {**bounds, "exclude_session_ids": excluded}]
    filters = [{}, {"session_id": "group"}, {"session_id": "forgotten"}, {"source": "cli"},
               {"conversation_id": "shared"}, {"role": "assistant"}, {"role": "user"}, {"role": "tool"},
               {"exclude_session_ids": ["now", "excluded"]}, *common[2:],
               dict(**bounds, role="assistant", source="discord", conversation_id="shared",
                    exclude_session_ids=excluded)]

    def ask(tool, query, options):
        result = json.loads(engine.handle_tool_call(tool, {"query": query, "limit": 30, **options}))
        assert "error" not in result and not result.get("timeout")
        return {r["store_id"] for r in result["hits" if tool == "lcm_recall" else "results"]}

    for n, question in enumerate(questions):
        for options in filters:
            words = {r["store_id"] for r in store.search("witness", limit=30, **options)}
            scan = {r["store_id"] for r in store._search_like("witness", limit=30, **options)}
            actual = set(ids(store, question, limit=30, **options))
            assert store._last_fts_index == "trigram"
            assert actual == words == scan, (question, options)
        options = common[n % len(common)]
        recall_filters = {"include": ("all", "verbatim", "summaries")[n % 3], **options}
        assert ask("lcm_recall", question, recall_filters) == ask("lcm_recall", "witness", recall_filters)
        scoped = filters[n % len(filters)]
        scope = "session" if "session_id" in scoped else "current" if n == 0 else "all"
        args = {"session_scope": scope, "content_scope": "history", **options, **scoped}
        assert ask("lcm_grep", question, args) == ask("lcm_grep", "witness", args)

    args = dict(query=questions[0], detail="answer_ready", include="verbatim", seen_refs=[], **common[0])
    first = json.loads(engine.handle_tool_call("lcm_recall", args))["hits"][0]
    assert first["session_id"] not in excluded
    args["seen_refs"] = [first["exact_ref"]]
    more = json.loads(engine.handle_tool_call("lcm_recall", args))["hits"]
    assert all(hit["session_id"] not in excluded and hit["exact_ref"] != first["exact_ref"] for hit in more)


def test_the_worker_waits_for_ingest_even_before_its_first_write(engine, monkeypatch):
    from threading import Event

    store = engine._store
    fill(store, "今天的通知")
    started, writing = Event(), Event()
    catch_up = boot.catch_up_trigrams

    def observe(*args, **kwargs):
        writing.set()
        return catch_up(*args, **kwargs)

    monkeypatch.setattr(boot, "_check_disk_space", lambda path: started.set() or True)
    monkeypatch.setattr(boot, "catch_up_trigrams", observe)
    with store.ingest_atomic(prelock=True):
        store._index_after_turn()
        assert started.wait(5)
        assert not writing.wait(0.1)
        store._acquire_ingest_prelock()
    boot.join_background_stem_backfills(10)
    assert writing.is_set() and complete(store.connection)


@pytest.mark.parametrize("background", [True, False])
def test_a_page_of_long_messages_ends_early_but_always_moves_on(tmp_path, monkeypatch, background):
    monkeypatch.setattr(boot, "dispatch_background_stem_backfill", lambda *a: None)
    monkeypatch.setattr(boot, "_TRIGRAM_PAGE_CHARS", 20)
    with closing(MessageStore(tmp_path / "lcm.db")) as store:
        fill(store, *["北京今天天气很好吗"] * 5, *["今天的通知" * 10] * 2, "short")  # 9, 50 and 5 characters
        conn, done, pages = store.connection, False, []
        while not done:
            done = boot.catch_up_trigrams(conn, build_message_trigram_fts_spec(), background=background)
            pages.append(int(boot._stem_metadata(conn, "fts_tri_through")))
        assert pages == [3, 6, 7]  # the row that passes the bound still belongs to the page, so one long row is a page
        assert indexed(conn) == [1, 2, 3, 4, 5, 6, 7]


def assert_edits_reach_index(store):
    def postings(piece):
        return store.connection.execute("SELECT rowid FROM messages_fts_tri WHERE messages_fts_tri MATCH ?",
                                        (piece,)).fetchall()

    # A previous turn may still be filling the index. This checks the settled writer.
    boot.join_background_stem_backfills(10)
    row, = fill(store, "昨日天気予報")
    assert ids(store, "天気予報") == [row] and store._last_fts_index == "trigram"
    with store.atomic():
        store.connection.execute("UPDATE messages SET content='明日運動会' WHERE store_id=?", (row,))
    assert ids(store, "運動会") == [row] and store._last_fts_index == "trigram"
    assert not postings("天気予報") and postings("運動会") == [(row,)]
    with store.atomic():
        store.connection.execute("DELETE FROM messages WHERE store_id=?", (row,))
    assert row not in indexed(store.connection) and not postings("運動会")
    assert not ids(store, "運動会") and store._last_fts_index == "trigram"


@pytest.mark.parametrize("route", ["open", "reopen", "recreate", "repair", "restore", "rotate", "second"])
def test_writer_tracks_edits_and_deletes(engine, tmp_path, route):
    store = engine._store
    fill(store, "unrelated")
    if route == "recreate":
        with closing(MessageStore(":memory:")) as fresh:
            fresh._close_connection()
            fresh._reopen_connection(require_existing=False)
            fill(fresh, "unrelated")
            assert_edits_reach_index(fresh)
        return
    if route == "reopen":
        store._close_connection()
        store._reopen_connection()
    elif route == "repair":
        assert "status: ok" in command._doctor_repair_apply_text(engine)
        boot.join_background_stem_backfills(10)
    elif route == "restore":
        copy = tmp_path / "restored.db"
        with closing(sqlite3.connect(copy)) as dest:
            store.backup(dest)
        with closing(MessageStore(copy)) as restored:
            assert_edits_reach_index(restored)
        return
    elif route == "rotate":
        engine.ingest([{"role": "user", "content": f"message {i}"} for i in range(100)])
        assert engine.rotate_active_session(apply=True)["ok"]
    elif route == "second":
        other = LCMEngine(config=engine._config, hermes_home=str(tmp_path / "home"))
        try:
            other.on_session_start("other", platform="cli")
            assert_edits_reach_index(other._store)
        finally:
            other.shutdown()
    assert_edits_reach_index(store)


def test_recall_does_not_wait_for_a_busy_writer(engine):
    import threading
    import time

    store = engine._store
    fill(store, "昨夜の天気予報")
    held, release = threading.Event(), threading.Event()

    def hold():
        with store._write_lock:
            held.set()
            release.wait(2)

    thread = threading.Thread(target=hold)
    thread.start()
    try:
        assert held.wait(1)
        store._trigram_usable = False
        start = time.monotonic()
        previous = recall(engine, "天気予報")
        baseline = time.monotonic() - start
        store._trigram_usable = True
        start = time.monotonic()
        answer = recall(engine, "天気予報")
        elapsed = time.monotonic() - start
        assert elapsed <= baseline + 0.050
        assert answer == previous and answer[0]
    finally:
        release.set()
        thread.join()
    boot.join_background_stem_backfills(10)
    assert complete(store.connection)


def test_recall_leaves_a_short_deadline_to_search(engine, monkeypatch):
    import time
    from hermes_lcm import tools

    store = engine._store
    fill(store, "昨夜の天気予報")
    queued = []
    monkeypatch.setattr("hermes_lcm.store.dispatch_background_stem_backfill", lambda *args: queued.append(args))
    tools._lcm_recall_fts_arm(engine, "天気予報", candidate_limit=10, deadline=time.monotonic() + 0.01,
                              excluded_session_ids=set())
    assert queued and not indexed(store.connection)


@pytest.mark.parametrize("word", ["猫", "東京"])
def test_long_question_keeps_a_separate_short_word(engine, word):
    common = "".join(chr(0x5000 + i) for i in range(80))
    fill(engine._store, common, f"先週の{word}です")
    hits, index = recall(engine, f"{common} {word}")
    assert f"先週の{word}です" in hits and index == "trigram"


def test_empty_selection_uses_the_previous_search(engine):
    pasted = "".join(chr(0x5000 + i) for i in range(80))
    row, = fill(engine._store, "昨日天気予報")
    assert ids(engine._store, f'{pasted} OR "昨日天気予報"') == [row]
    assert engine._store._last_fts_index != "trigram"


def test_long_question_keeps_a_quoted_phrase(engine):
    pasted = "".join(chr(0x5000 + i) for i in range(80))
    phrase, other = fill(engine._store, "昨日天気予報", pasted[:3])
    assert set(ids(engine._store, f'{pasted} OR "昨日天気予報"')) == {phrase, other}


@pytest.mark.parametrize("bad_mark", ["damaged", "100foo", "99999999999999999999999"])
def test_a_damaged_mark_of_the_index_does_not_stop_a_search(engine, caplog, bad_mark):
    store = engine._store
    row, = fill(store, FACTS["zh"])
    store.connection.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES ('fts_tri_through', ?)", (bad_mark,))
    store.connection.commit()
    with caplog.at_level("WARNING"):
        snippets, _index = recall(engine, "重启 服务器")
    assert any("服务器" in snippet for snippet in snippets)
    assert boot._stem_metadata(store.connection, "fts_tri_through") == str(row)
    assert boot._stem_metadata(store.connection, "fts_tri_state") == "ready"
    warnings = [r.message for r in caplog.records if r.levelname == "WARNING" and "damaged" in r.message.lower()]
    assert len(warnings) == 1
    caplog.clear()
    with caplog.at_level("WARNING"):
        snippets, _index = recall(engine, "重启 服务器")
    assert any("服务器" in snippet for snippet in snippets)
    assert not [r for r in caplog.records if r.levelname == "WARNING" and "damaged" in r.message.lower()]


def test_damaged_mark_resets_index_and_rebuilds_across_pages(engine, monkeypatch, caplog):
    store = engine._store
    first, second = fill(store, FACTS["zh"], "昨天我们部署了新的数据库备份服务")
    spec = build_message_trigram_fts_spec()
    assert boot.catch_up_trigrams(store.connection, spec)
    # Leave a stale docsize row to verify 'delete-all' clears it on repair.
    store.connection.execute("INSERT OR REPLACE INTO messages_fts_tri(rowid, content) VALUES (99999, '旧残留词')")
    store.connection.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES ('fts_tri_through', '12.5')")
    store.connection.commit()
    monkeypatch.setattr(boot, "_TRIGRAM_PAGE_CHARS", 1)
    with caplog.at_level("WARNING"):
        assert not boot.catch_up_trigrams(store.connection, spec)
        assert boot._stem_metadata(store.connection, "fts_tri_state") == "backfilling"
        assert boot._stem_metadata(store.connection, "fts_tri_through") == str(first)
        assert store.connection.execute("SELECT 1 FROM messages_fts_tri_docsize WHERE id = 99999").fetchone() is None
        assert boot.catch_up_trigrams(store.connection, spec)
    assert boot._stem_metadata(store.connection, "fts_tri_state") == "ready"
    assert boot._stem_metadata(store.connection, "fts_tri_through") == str(second)
    warnings = [r.message for r in caplog.records if r.levelname == "WARNING" and "damaged" in r.message.lower()]
    assert len(warnings) == 1
