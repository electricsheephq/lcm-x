"""A word hit in lcm_recall shows up to 300 characters of its message, not only SQLite's 40 words (#2224)."""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from hermes_lcm import recall_delivery, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG
from hermes_lcm.store import MessageStore


@pytest.fixture
def engine(tmp_path):
    """Shipped settings except the store path; no embeddings package, so words only (a catalog install)."""
    config = LCMConfig(database_path=str(tmp_path / "lcm.db"))
    store = MessageStore(config.database_path, ingest_protection_config=config)
    dag = SummaryDAG(config.database_path)
    yield SimpleNamespace(_config=config, _store=store, _dag=dag, _hermes_home=str(tmp_path), current_session_id="new")
    dag.close()
    store.close()


def ask(engine, query, **args):
    payload = json.loads(tools.lcm_recall({"query": query, **args}, engine=engine))
    assert payload["provenance"]["arms_run"] == ["fts"], payload["provenance"]
    return payload


def put(engine, content):
    return engine._store.append("old", {"role": "assistant", "content": content})


def marked_piece(engine, query):
    return json.loads(tools.lcm_grep({"query": query, "session_scope": "all"}, engine=engine))["results"][0]["snippet"]


BEFORE = "We compared five venues in the old town and wrote down what each of them costs per evening. "
AFTER = ("so it goes on and on with a lot of small words in it as we do in a chat, and then I said to you that "
         "it is as it was, and so it is to be, or so I say, and ")  # 44 words


def test_answer_just_outside_the_40_words_is_shown(engine):
    # More than 40 short words after the match: the shipped piece ends before the name.
    content = BEFORE * 4 + "The harbour restaurant " + AFTER + "we do it at the Kestrel. " + BEFORE * 4
    store_id = put(engine, content)
    piece = marked_piece(engine, "harbour restaurant")
    assert "Kestrel" not in piece and len(piece) < 300
    hit = ask(engine, "harbour restaurant")["hits"][0]
    assert hit["store_id"] == store_id
    assert "Kestrel" in hit["snippet"]
    assert len(hit["snippet"]) == 300 and hit["snippet"] in content
    # Opening the message still starts at its beginning.
    assert hit["expand_hint"] == f"lcm_expand(store_id={store_id}, content_offset=0)"


def test_short_message_is_shown_whole(engine):
    content = ("I am at the harbour restaurant. " + "a b c d e f g h i j k l m n o p q r s t u v w x y z " * 3
               + "My old name was Johnson.")
    assert len(content) < 300
    put(engine, content)
    assert "Johnson" not in marked_piece(engine, "harbour restaurant")
    assert ask(engine, "harbour restaurant")["hits"][0]["snippet"] == content


@pytest.mark.parametrize("words", ["harbour restaurant", "incomprehensibilities internationalization"])
@pytest.mark.parametrize("lead", [0, 3, 40], ids=["start", "near-start", "late"])
def test_nothing_the_piece_showed_is_lost(engine, words, lead):
    """Also when the marks and long words push the piece itself over 300 characters."""
    content = (BEFORE * lead + f"{words} " + " ".join(f"{words.split()[i % 2]}{'' if i % 3 else ' extraordinarily'}"
                                                       for i in range(60)) + " " + BEFORE * 3).strip()
    put(engine, content)
    shown = marked_piece(engine, words)[:300].replace(">>>", "").replace("<<<", "").strip(".<> \n")
    snippet = ask(engine, words)["hits"][0]["snippet"]
    assert shown in snippet and snippet in content and len(snippet) == 300


def test_a_piece_that_shows_the_whole_message_stays(engine):
    put(engine, "The harbour restaurant is the Kestrel.")
    assert ask(engine, "harbour restaurant")["hits"][0]["snippet"] == "The >>>harbour<<< >>>restaurant<<< is the Kestrel."


def test_emoji_hit_is_filled_too(engine):
    content = BEFORE * 4 + "🦄 " + "x" * 60 + " Kestrel " + BEFORE * 4
    put(engine, content)
    snippet = ask(engine, "🦄")["hits"][0]["snippet"]
    assert "Kestrel" in snippet and len(snippet) == 300 and snippet in content


def test_text_with_the_marks_in_it_keeps_the_piece(engine):
    """A Python prompt in the message: the marks cannot be told apart, so the shipped piece stays."""
    content = BEFORE * 4 + ">>> harbour restaurant >>> print(1) " + BEFORE * 4
    put(engine, content)
    assert ask(engine, "harbour restaurant")["hits"][0]["snippet"] == marked_piece(engine, "harbour restaurant")[:300]


def test_answer_ready_keeps_its_text_and_its_offsets(engine, monkeypatch):
    """Beyond the opened hits a citation is the shown text itself, so it must stand at the published offset."""
    for index in range(12):
        # The match is within SQLite's 40 words but behind character 300, so the piece carries no mark.
        engine._store.append(f"old-{index}", {"role": "user", "content": (
            "> " + f"{'城' * 330}{index} harbour restaurant " + BEFORE * 2)})
    with_it = ask(engine, "harbour restaurant", limit=12, detail="answer_ready")
    unopened = [hit for hit in with_it["hits"] if "content" not in hit]
    assert unopened
    for hit in unopened:
        content = engine._store.get(hit["store_id"])["content"]
        at = hit["content_offset"]
        assert content[at:at + hit["content_returned_chars"]] == hit["snippet"]
    monkeypatch.setattr(tools, "_lcm_recall_filled_snippet", lambda *_: None)
    without = ask(engine, "harbour restaurant", limit=12, detail="answer_ready")
    assert [hit["snippet"] for hit in with_it["hits"]] == [hit["snippet"] for hit in without["hits"]]


def test_the_reranker_reads_the_word_searchs_own_piece(engine, monkeypatch):
    put(engine, BEFORE * 4 + "The harbour restaurant " + AFTER + BEFORE * 4)
    rows, reason = tools._lcm_recall_fts_arm(engine, "harbour restaurant", candidate_limit=8,
                                             deadline=time.monotonic() + 30, excluded_session_ids=set())
    assert reason is None and ">>>harbour<<<" in rows[0]["snippet"] and len(rows[0]["_filled_snippet"]) == 300


def test_grep_keeps_the_marked_piece(engine):
    put(engine, BEFORE * 4 + "The harbour restaurant " + AFTER + BEFORE * 4)
    assert ">>>harbour<<<" in marked_piece(engine, "harbour restaurant")


def test_only_the_shown_text_changes(engine, monkeypatch):
    """Same hits, same order, same scores, and no read of the store more than without it."""
    for index in range(12):
        put(engine, BEFORE * (index % 5) + f"The harbour restaurant number {index} " + AFTER + BEFORE * 3)
    with_it = ask(engine, "harbour restaurant", limit=12)
    monkeypatch.setattr(tools, "_lcm_recall_filled_snippet", lambda *_: None)
    without = ask(engine, "harbour restaurant", limit=12)
    assert len(with_it["hits"]) == 12
    assert [h["snippet"] for h in with_it["hits"]] != [h["snippet"] for h in without["hits"]]
    for payload in (with_it, without):
        for hit in payload["hits"]:
            hit.pop("snippet"), hit.pop("score")  # the score holds the age at the moment of the call
        payload["provenance"].pop("elapsed_ms", None)
    assert with_it == without


def test_a_piece_replaced_by_fusion_or_strict_selection_stays(engine):
    """The filled text stands in only for the word search's own piece."""
    entry = {"hit": {"kind": "message_excerpt", "store_id": 1, "session_id": "s", "snippet": "the chunk's text",
                     "_fts_snippet": "a >>>piece<<<", "_filled_snippet": "a piece and more"}}
    assert recall_delivery.shown_snippet(entry["hit"], 300) == "the chunk's text"
    entry["hit"]["snippet"] = "a >>>piece<<<"
    assert recall_delivery.shown_snippet(entry["hit"], 300) == "a piece and more"
