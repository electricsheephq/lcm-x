"""The default recall preview explains the hit even when a chunk won fusion (#2224)."""

import pytest

from tests.test_lcm_recall import _recall, _seed_chunk_vectors, recall_engine as recall_engine


def preview(engine, monkeypatch, text, query, *, offset=0, role="user"):
    key = engine._store.append("garden", {"role": role, "content": text})
    _seed_chunk_vectors(engine, [(key, 0, offset, len(text), [1.0, 0.0])])
    answer = _recall(engine, monkeypatch, query=query, include="verbatim")
    hit, = answer["hits"]
    assert hit["store_id"] == key and "chunk" in hit["arms"]
    assert len(hit["snippet"]) <= min(300, len(text) - offset)
    return hit["snippet"]


def test_a_word_past_character_300_is_visible(recall_engine, monkeypatch):
    text = "pear " * 67 + "quince in the garden"
    piece = preview(recall_engine, monkeypatch, text, "quince")
    assert piece.startswith("...") and piece.endswith("quince in the garden")
    assert piece[3:].lstrip().startswith("pear ")


def test_the_word_can_precede_the_winning_chunk(recall_engine, monkeypatch):
    text = "quince in the garden " + "pear " * 150
    assert preview(recall_engine, monkeypatch, text, "quince", offset=350).startswith("quince")


@pytest.mark.parametrize("query, found", [
    ("苹果树", "园里的苹果树开花了"), ("りんご", "赤いりんごです"), ("사과나무", "사과나무에서"),
    ("สวนผลไม้", "ในสวนผลไม้วันนี้"), ("تفاحة", "والتفاحة"), ("gardens", "garden"), ("Kit's", "Kit"),
    ('"red pear"', "red, pear"),
])
def test_the_form_that_matched_is_visible(recall_engine, monkeypatch, query, found):
    text = "red and pear " + "plum " * 80 + found + " " + "plum " * 80
    piece = preview(recall_engine, monkeypatch, text, query)
    assert found in piece


def test_distinct_words_win_then_rarity_then_the_earliest_place(recall_engine, monkeypatch):
    gap = "plum " * 90
    text = "pear " * 90 + "apple pear " + gap + "first pear quince " + gap + "last pear quince " + gap + "apple " * 8
    piece = preview(recall_engine, monkeypatch, text, "apple pear quince")
    assert "first pear quince" in piece and piece.startswith("...") and piece.endswith("...")


def test_a_meaning_only_hit_keeps_the_chunk(recall_engine, monkeypatch):
    text = "plum " * 80 + "quinceberry"
    assert preview(recall_engine, monkeypatch, text, "quince") == text[:300]


def test_tool_output_does_not_open_a_later_part(recall_engine, monkeypatch):
    text = "plum " * 80 + "quince confidential"
    assert preview(recall_engine, monkeypatch, text, "quince", role="tool") == text[:300]


def test_more_different_words_beat_one_rare_word(recall_engine, monkeypatch):
    text = "quince " + "plum " * 90 + "apple pear " * 40
    piece = preview(recall_engine, monkeypatch, text, "quince apple pear")
    assert "apple pear" in piece


def test_a_long_word_before_the_match_does_not_hide_it_on_word_search_alone(recall_engine, monkeypatch):
    text = "城" * 330 + " quince in the garden"
    recall_engine._store.append("garden", {"role": "assistant", "content": text})
    recall_engine._config.embeddings_enabled = False
    hit, = _recall(recall_engine, monkeypatch, query="quince")["hits"]
    assert hit["arms"] == ["fts"] and "quince" in hit["snippet"]


@pytest.mark.parametrize("protected", [
    "data:image/png;base64," + "A" * 300,
    "[Externalized payload: kind=raw_payload; role=assistant; chars=1200; bytes=1200; ref=raw.json]",
])
def test_previews_do_not_move_into_pictures_or_saved_output(recall_engine, monkeypatch, protected):
    text = "plum " * 80 + "quince " + protected
    assert preview(recall_engine, monkeypatch, text, "quince") == text[:300]


def test_only_the_text_left_after_masking_is_shown(recall_engine, monkeypatch):
    text = "plum " * 80 + "quince [REDACTED]"
    piece = preview(recall_engine, monkeypatch, text, "quince")
    assert piece.endswith("quince [REDACTED]")
