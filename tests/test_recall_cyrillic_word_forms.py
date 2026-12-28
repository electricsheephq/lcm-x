"""lcm_recall finds the other forms of Russian (Cyrillic) words; every other query stays as it was."""
import json
import re

import pytest

from hermes_lcm import store as store_module
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.search_query import build_recall_or_query, sanitize_fts5_query, widen_cyrillic_terms


@pytest.fixture
def engine(tmp_path):
    engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db")), hermes_home=str(tmp_path / "home"))
    engine.on_session_start("now", platform="telegram", conversation_id="chat-now", context_length=200_000)
    yield engine
    engine.shutdown()


def fill(engine, *texts):
    rows = [{"role": "user", "content": text, "timestamp": 1_750_000_000 + i} for i, text in enumerate(texts)]
    engine._store.append_batch("earlier", rows, [20] * len(rows), conversation_id="chat-earlier")


def recall(engine, query, tool="lcm_recall", **args):
    answer = json.loads(engine.handle_tool_call(tool, {"query": query, **args}))
    return [hit["snippet"] for hit in answer.get("hits") or answer.get("results") or []]


def sent(query):
    return widen_cyrillic_terms(sanitize_fts5_query(build_recall_or_query(query), allow_operators=True))


FACT = "Мы перезапустили старый сервер в подвале."


@pytest.mark.parametrize("question", [
    "Что с перезапуском серверов?",
    "СЕРВЕРАМИ",                            # one word, capitals
    "Kubernetes: перезапуск серверов",      # mixed scripts
    'что с "другой фразой" и серверами?',   # a quoted phrase beside it
])
def test_recall_finds_other_forms_of_russian_words(engine, question):
    fill(engine, "Вчера шёл дождь.", FACT, "The weather was fine.")
    hits = recall(engine, question)
    assert [re.sub(">>>|<<<", "", hit) for hit in hits] == [FACT]


def test_the_word_as_asked_ranks_before_its_other_forms(engine):
    fill(engine, "На серверах тихо.", "Нет сервера сегодня.", "На серверах шумно.")
    assert "сервера" in recall(engine, "сервера")[0]


@pytest.mark.parametrize("name", ["Toyota", "Олег"])
def test_a_word_without_other_forms_keeps_its_weight_beside_longer_words(engine, name):
    fill(engine, *[f"Зимняя дорога {i}." for i in range(9)], *[f"Погода хорошая {i}." for i in range(200)], f"{name} ждёт.")
    assert recall(engine, f"зимняя {name}")[0] == f">>>{name}<<< ждёт."


def test_plain_index_answers_with_the_same_forms(engine, monkeypatch):
    fill(engine, FACT)
    monkeypatch.setattr(store_module.MessageStore, "_stem_state", lambda self: "")
    assert recall(engine, "перезапуск серверов")


@pytest.mark.parametrize("question, first", [("серверами", "messages_fts_stem fts"), ("servers", "numbered_keys keys")])
def test_only_a_widened_question_walks_its_matches_for_the_page(engine, question, first):
    fill(engine, FACT, "Two servers.")
    statements = []
    engine._store._conn.set_trace_callback(statements.append)
    assert engine._store.search(build_recall_or_query(question), allow_operators=True, stemmed=True, sort="relevance")
    engine._store._conn.set_trace_callback(None)
    pages = [re.search(r"AS snippet\s+FROM (\w+ \w+)", sql, re.IGNORECASE) for sql in statements if "numbered_keys" in sql]
    assert pages and {page.group(1) for page in pages} == {first}


def test_grep_still_searches_the_words_as_typed(engine):
    fill(engine, FACT)
    assert recall(engine, "серверами подвалами", tool="lcm_grep", session_scope="all") == []
    assert engine._store.search("серверами", stemmed=True) == []


def test_what_is_sent_to_the_index():
    assert sent("серверами") == "серверами OR сервер*"
    assert sent("книга и дом") == "книга OR и OR дом OR книг* OR и OR дом"  # one letter less; under five letters none
    assert sent("Kubernetes перезапуск") == "Kubernetes OR перезапуск OR Kubernetes OR перезап*"
    assert sent('"старый сервер" подвалами') == '"старый сервер" OR подвалами OR "старый сервер" OR подвал*'
    assert sent("підʼїздами љубави") == "підʼїздами OR љубави OR підʼїзд* OR љубав*"
    assert widen_cyrillic_terms("серве\u0301рами") == "серве\u0301рами OR серве\u0301р*"  # a stress mark


@pytest.mark.parametrize("query", [
    "When did we restart the servers?", "naïve café über straße", "Ελληνικά ερώτηση", "متى أعدنا تشغيل الخادم",
    "什么时候重启服务器", "サーバーを再起動", "서버를 언제 재시작", "เซิร์ฟเวอร์", '"exact phrase" NOT NEAR', "ERR_42_TIMEOUT",
    "кот дом", '"старый сервер"', "",
])
def test_other_queries_stay_byte_for_byte(query):
    built = sanitize_fts5_query(build_recall_or_query(query), allow_operators=True)
    assert widen_cyrillic_terms(built) == built


@pytest.mark.parametrize("match", ["сервера NOT подвала", "сервера подвала", "сервера AND подвала OR старого"])
def test_a_query_with_other_operators_keeps_its_meaning(match):
    assert widen_cyrillic_terms(match) == match


def test_a_pasted_text_is_searched_as_before(engine):
    fill(engine, FACT)
    letters = "абвгдежзиклмнопрст"
    words = [a + b + c + "ание" for a in letters for b in letters for c in letters]
    query = " OR ".join([*words[:15], "сервер"])
    assert widen_cyrillic_terms(query) != query
    query = " OR ".join([*words[:16], "сервер"])
    assert widen_cyrillic_terms(query) == query
    assert engine._store.search(" OR ".join([*words[:3000], "старый"]), allow_operators=True, stemmed=True, sort="relevance")
    assert engine._store._last_fts_index == "stem"
