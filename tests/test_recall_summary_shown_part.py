"""A summary hit in lcm_recall shows its part with the question's words, not always its first 300 characters (#950)."""
from __future__ import annotations

import pytest

from hermes_lcm import recall_delivery, tools
from hermes_lcm.recall_delivery import question_words, shown_snippet, summary_part
from tests import test_lcm_recall as base

recall_engine = base.recall_engine
QUESTION = "What budget limit applies to the garden fence?"
FILL = "- Several smaller appointments were moved and later kept by everyone.\n"  # 70 characters
ANSWER = "- Budget limit for the garden fence: 4711 euros, not to be exceeded.\n"


def part(text, query=QUESTION):
    return summary_part(text, question_words(query), 300)


@pytest.mark.parametrize("when", ["", " on 26 December 2026"])
def test_source_numbers_do_not_move_the_answer(when):
    question = f"What paint did we choose{when}?"
    changed = []
    for i in range(30):
        body = FILL * (5 + i) + "- Paint: decided on green." + ("\n" + FILL * 6 if i % 2 else "")
        hint = "\nExpand for details about: paint" if i % 3 else ""
        expected = part(body + hint, question)
        assert "decided on green" in expected
        shown = part(body + f"\n#{100 + i}-{200 + i}, 2026-12-26" + hint, question)
        if shown != expected:
            changed.append((i, "decided on green" in shown))
    assert not changed, (len(changed), "answers missing", sum(not found for _, found in changed))


def test_the_line_that_answers_is_shown_from_its_start():
    text = FILL * 6 + ANSWER + FILL * 6
    assert part(text) == text[420:720] and part(text).startswith(ANSWER)


def test_the_summary_is_read_without_case():
    text = FILL * 6 + ANSWER.upper() + FILL * 6
    assert part(text).startswith(ANSWER.upper())


@pytest.mark.parametrize("topics", ["Expand for details about: garden fence, budget limit, what applies",
                                    "- **Expand for details about:** garden fence, budget limit, what applies"])
def test_the_closing_line_with_the_topics_does_not_count(topics):
    """It names every topic of the summary and holds no answer."""
    text = "- Fence: the limit is 4711 euros.\n" + FILL * 8 + topics
    assert part(text) == text[:300]
    text = FILL * 6 + ANSWER + FILL * 8 + topics
    assert part(text).startswith(ANSWER)


def test_a_name_with_underscores_is_found_as_recall_searches_for_it():
    text = FILL * 6 + "- `max_retry_count` is 7 now.\n" + FILL * 6
    assert part(text, "max_retry_count?").startswith("- `max_retry_count` is 7")


def test_the_words_of_a_long_line_do_not_push_the_next_line_out():
    """A line longer than 300 characters ends with one word, the next line answers: that line is whole."""
    text = "so it went on " * 40 + "with the fence again " + "and on it went " * 14 + "\n" + ANSWER.strip() + "\n" + FILL * 5
    assert ANSWER.strip() in part(text)


def test_question_words_ignore_case_and_leave_small_words_out():
    assert question_words('What LIMIT applies to the "Garden fence"?') == {"limit", "applies", "garden", "fence"}


@pytest.mark.parametrize("text, query", [
    (FILL * 8, QUESTION),  # none of the words
    (ANSWER + FILL * 6 + ANSWER + FILL * 3, QUESTION),  # as good further down: the earlier place
    (FILL * 2 + ANSWER + FILL * 6 + "- The fence came up.\n" + FILL * 3, QUESTION),  # worse further down
    (FILL * 6 + ANSWER, "what is it for?"),  # only small words
    (FILL * 6 + ANSWER, "庭の柵の予算の上限は?"),  # no spaces between the words
    (FILL * 2 + ANSWER, QUESTION),  # shorter than 300
    ("", QUESTION),
])
def test_without_a_better_place_the_beginning_stays(text, query):
    assert part(text, query) == text[:300]


def test_one_word_often_does_not_beat_different_words():
    text = FILL * 5 + "- Fence, fence, fence, fence and fence.\n" + FILL * 5 + ANSWER + FILL * 5
    assert part(text).startswith(ANSWER)


def test_ties_go_to_the_earlier_place():
    first, second = ANSWER.replace("4711", "1111"), ANSWER.replace("4711", "2222")
    text = FILL * 5 + first + FILL * 5 + second + FILL * 5
    assert part(text).startswith(first)


def test_a_line_cut_before_its_answer_does_not_count():
    """All words stand in the first 300 characters, the answer just behind them."""
    text = FILL * 3 + "- " + "x" * 54 + " budget limit for the garden fence: 4711 euros.\n" + FILL * 5
    assert "fence" in text[:300] and "4711" not in text[:300]
    assert part(text) == text[210:510] and "4711" in part(text)
    last = text[:text.index("euros") + len("euros.")]  # the same as the last line, without a line break
    assert part(last) == last[-300:] and "4711" in part(last)


def test_a_line_cut_at_the_end_of_a_later_place_does_not_count_either():
    """The first word opens a place whose last line would be cut before the answer; the line's own start is better."""
    text = FILL * 5 + "- The fence came up.\n" + FILL * 3 + "- " + "x" * 33 + " budget limit for the garden fence: 4711 euros.\n" + FILL * 5
    assert "garden fence" in text[350:650] and "4711" not in text[350:650]
    assert "4711" in part(text) and part(text).startswith("- xxx")


def test_a_line_longer_than_300_shows_the_words_in_the_middle():
    text = ("so it went on " * 40) + "the garden fence budget limit is 4711 euros " + "for that fence " + ("and on it went " * 40)
    shown = part(text)
    at = text.index("garden")
    end = text.index("limit") + len("limit")
    assert len(shown) == 300 and shown == text[(at + end - 300) // 2:][:300]


def test_words_near_the_start_of_a_long_line_show_the_line_from_its_start():
    text = FILL * 6 + "- About the garden fence we said that the budget limit is 4711 euros " + "and on it went " * 40
    assert part(text) == text[420:720]


def test_words_on_both_sides_of_the_300th_character_of_a_long_line_are_shown_together():
    text = "and on it went " * 16 + "the garden needs work, " + "so it went on " * 4 + "fence budget 4711 euros " + "and on it went " * 40
    assert "garden" in text[:300] and "fence" not in text[:300]
    shown = part(text, "garden fence")
    assert "garden" in shown and "fence budget 4711 euros" in shown and len(shown) == 300
    later = FILL * 6 + text
    assert part(later, "garden fence") == later[420:][text.index(shown):][:300]


def test_two_words_in_passing_do_not_hide_the_later_line_that_answers():
    """Both places hold both words: what was shown before the places around a word came, stays."""
    text = ("and on it went " * 20)[:280] + "garden, and then some of the fence " + "so it went on " * 25 + (
        "\nGarden fence: approved budget €500.\n") + FILL * 5
    assert text.index("garden") == 280 and text.index("fence") > 300
    assert "approved budget €500" in part(text, "garden fence")


def test_a_line_that_fits_is_never_cut_at_its_start_for_a_word_of_the_next_line():
    text = FILL * 6 + "- " + "x" * 240 + " in the garden.\n" + "- The fence comes later, when the ground is dry again.\n" + FILL * 5
    assert part(text, "garden fence") == text[420:720] and "fence comes later, when the ground is dry" not in text[420:720]


def test_the_last_line_is_shown_with_300_characters():
    text = FILL * 6 + ANSWER.strip()
    assert part(text) == text[-300:] and part(text).endswith(ANSWER.strip())


@pytest.fixture
def engine(recall_engine):
    recall_engine.texts = {}
    rows = []
    for index in range(4):
        text = FILL * (6 + index) + ANSWER.replace("4711", str(4711 + index)) + FILL * 6
        node = base._add_summary(recall_engine, text, session_id=f"session-{index}", created_at=10.0 + index)
        recall_engine.texts[node] = text
        rows.append((node, [1.0, index / 10]))
    short = base._add_summary(recall_engine, "- The garden fence is blue.", session_id="session-short", created_at=9.0)
    recall_engine.texts[short] = "- The garden fence is blue."
    recall_engine._store.append("session-m", {"role": "user", "content": FILL * 6 + ANSWER + FILL * 6})
    base._seed_summary_vectors(recall_engine, [*rows, (short, [1.0, 0.5])])
    return recall_engine


def ask(engine, monkeypatch, **args):
    payload = base._recall(engine, monkeypatch, query=QUESTION, scope_bias=0.0, **args)
    payload["provenance"].pop("elapsed_ms", None)
    for hit in payload["hits"]:
        hit.pop("score", None)  # it holds the age at the moment of the call
    return payload


def as_before(monkeypatch):
    monkeypatch.setattr(recall_delivery, "summary_part", lambda text, _words, chars: text[:chars])


def test_lcm_recall_shows_the_answer_and_changes_nothing_else(engine, monkeypatch):
    now = ask(engine, monkeypatch)
    as_before(monkeypatch)
    before = ask(engine, monkeypatch)
    summaries = [hit for hit in now["hits"] if hit["kind"] == "summary"]
    assert len(summaries) == 5
    for hit in summaries:
        text = engine.texts[hit["node_id"]]
        assert hit["snippet"] in text
        assert hit["snippet"] == text or hit["snippet"].startswith("- Budget limit for the garden fence: 471")
    for hit, old in zip(now["hits"], before["hits"], strict=True):
        if hit["kind"] == "summary":
            assert old.pop("snippet") == engine.texts[hit["node_id"]][:300]
            hit.pop("snippet")
    assert any("snippet" in hit for hit in now["hits"])  # the message hit is compared with its text
    assert now == before


@pytest.mark.parametrize("args", [
    {"detail": "answer_ready"},
    {"detail": "answer_ready", "strict": False},
], ids=["answer-ready", "answer-ready-with-summaries"])
def test_the_other_forms_are_as_before(engine, monkeypatch, args):
    args = dict(args)
    engine._config.recall_reference_strict = args.pop("strict", True)
    now = ask(engine, monkeypatch, **args)
    as_before(monkeypatch)
    assert now["hits"] and now == ask(engine, monkeypatch, **args)
    if not engine._config.recall_reference_strict:
        assert {hit["snippet"] for hit in now["hits"] if hit["kind"] == "summary"} == {
            text[:300] for text in engine.texts.values()}


def test_the_ranking_and_the_reranker_go_on_seeing_the_beginning(engine, monkeypatch):
    seen = []
    rerank = tools._lcm_recall_rerank

    def look(*args, **kwargs):
        ordered = next(value for value in [*args, *kwargs.values()] if isinstance(value, list))
        seen.extend(entry["hit"] for entry in ordered if entry["hit"]["kind"] == "summary")
        return rerank(*args, **kwargs)

    monkeypatch.setattr(tools, "_lcm_recall_rerank", look)
    ask(engine, monkeypatch)
    assert len(seen) == 5
    assert all(hit["snippet"] == engine.texts[hit["node_id"]][:300] for hit in seen)


def test_no_private_field_leaves_recall(engine, monkeypatch):
    for args in ({}, {"detail": "answer_ready"}):
        assert not [key for hit in ask(engine, monkeypatch, **args)["hits"] for key in hit if key.startswith("_")]


def test_a_summary_without_its_text_keeps_its_snippet():
    assert shown_snippet({"kind": "summary", "snippet": "the beginning"}, 300, question_words(QUESTION)) == "the beginning"
