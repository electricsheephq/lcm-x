"""The finite count sees only a preview after the saved picture matches the original row."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from tests.test_evidence_is_the_persons_words import VACATIONS, compile_auto
from tests.test_issue_2989_picture_message_once import asked, opened, saved


BALI = {"role": "user", "content": "I took a vacation to Bali on 2023-10-19.", "timestamp": 1_700_000_900.0}


@pytest.mark.parametrize("long, event", [(True, True), (False, True), (True, False)], ids=["cut", "intact", "unrelated"])
def test_a_count_cannot_certify_a_cut_picture_caption(tmp_path, long, event):
    words = "blue sky " * (50 if long else 1)
    middle = "I took a vacation to Oslo on 2023-09-03. " if event else "A fine sunset. "
    caption = words + middle + words.rstrip()
    parts = asked(caption, 1)
    picture = {"role": "user", "content": parts, "timestamp": 1_700_000_000.0}
    with opened(tmp_path) as engine:
        engine.ingest([deepcopy(picture)])
    with opened(tmp_path) as engine:
        engine.ingest([dict(picture, content=saved(caption, 1)), dict(BALI)])
        stub, plain = engine._store.get_session_messages("S")
        assert stub["content"].startswith("[Externalized payload: kind=media_payload")
        assert ("Oslo" in stub["content"]) is not long and plain["content"] == BALI["content"]
        result = compile_auto(SimpleNamespace(engine=engine), [], VACATIONS)
        if long and event:
            assert not result["finite_coverage"] and result["computation"] is None, result["computation"]
            assert result["coverage_certificate"]["truncated"] and result["reason_code"] == "finite_scan_truncated"
        else:
            assert result["finite_coverage"] and result["coverage_certificate"]["distinct_keys"] == 1 + event


@pytest.mark.xfail(strict=True, raises=pytest.fail.Exception, reason="A text stub hides the middle event")
def test_a_large_text_with_an_unseen_vacation_cannot_certify_the_count(tmp_path):
    pad = "The tomatoes grow. " * 3500
    with opened(tmp_path) as engine:
        engine.ingest([{"role": "user", "content": pad + "I took a vacation to Oslo on 2023-09-03. " + pad,
                        "timestamp": 1_700_000_000.0},
                       dict(BALI)])
        stub, _ = engine._store.get_session_messages("S")
        assert stub["content"].startswith("[Externalized payload: kind=raw_payload") and "Oslo" not in stub["content"]
        result = compile_auto(SimpleNamespace(engine=engine), [], VACATIONS)
        if result["finite_coverage"] and result["computation"]["result_value"] == 1:
            pytest.fail("Only Bali counted, certified complete")
        assert not result["finite_coverage"]


@pytest.mark.parametrize("event, count", [
    ("A fine sunset.", 1),
    ("I took a vacation to Oslo on 2022-09-03.", 1),
    ("I took a trip to Oslo on 2023-09-03.", 1),
    ("I took a vacation to Oslo on 2023-09-03.", None),
], ids=["unrelated", "last-year", "other-unit", "this-year"])
def test_a_last_picture_in_an_old_chat_is_checked_from_its_file(tmp_path, event, count):
    pad = "blue sky " * 50
    with opened(tmp_path) as engine:
        engine.ingest([{"role": "user", "content": asked(pad + event + " " + pad, 1), "timestamp": 1_700_000_000.0}])
        stub, = engine._store.get_session_messages("S")
        assert event not in stub["content"] and not engine._host_rewrite_override_content(stub)
    with opened(tmp_path, "B") as engine:
        engine.ingest([dict(BALI)])
        result = compile_auto(SimpleNamespace(engine=engine), [], VACATIONS)
        if count is None:
            assert not result["finite_coverage"] and result["reason_code"] == "finite_scan_truncated"
            assert result["computation"] is None
        else:
            assert result["finite_coverage"] and result["computation"]["result_value"] == count


@pytest.mark.parametrize("front, middle, count", [
    ('I took   a vacation to Oslo [with "friends"; in town] on 2023-09-03. ', "", 2),
    ("", "I took a vacation to Oslo on 2022-09-03. ", 1),
], ids=["visible", "last-year"])
def test_a_saved_caption_only_vetoes_missing_events_in_the_window(tmp_path, front, middle, count):
    pad = "blue sky " * 50
    caption = front + pad + middle + pad.rstrip()
    picture = {"role": "user", "content": asked(caption, 1), "timestamp": 1_700_000_000.0}
    with opened(tmp_path) as engine:
        engine.ingest([deepcopy(picture)])
    with opened(tmp_path) as engine:
        engine.ingest([dict(picture, content=saved(caption, 1)), dict(BALI)])
        stub, _ = engine._store.get_session_messages("S")
        assert engine._host_rewrite_override_content(stub) and ("Oslo" in stub["content"]) is bool(front)
        result = compile_auto(SimpleNamespace(engine=engine), [], VACATIONS)
        assert result["finite_coverage"] and result["computation"]["result_value"] == count


@pytest.mark.parametrize("limit", ["foreign", "ninth", "oversize"])
def test_a_caption_must_be_read_in_full_in_its_own_session(tmp_path, limit):
    with opened(tmp_path) as engine:
        ask = SimpleNamespace(engine=engine)
        picture = {"role": "user", "content": asked("blue sky " * 50, 1), "timestamp": 1_700_000_000.0}
        engine.ingest([deepcopy(picture), dict(BALI)])
        stub, _ = engine._store.get_session_messages("S")
        assert compile_auto(ask, [], VACATIONS)["finite_coverage"]
        if limit == "oversize":
            parts = asked("blue sky " * 50, 2)
            parts[1]["image_url"]["url"] += "2" * (1 << 20)
            engine.ingest([picture, dict(BALI), dict(picture, content=parts, timestamp=1_700_001_900.0)])
        else:
            for _ in range(8 if limit == "ninth" else 1):
                engine._store.append("S" if limit == "ninth" else "B", dict(picture, content=stub["content"]))
        result = compile_auto(ask, [], VACATIONS)
        assert not result["finite_coverage"] and result["reason_code"] == "finite_scan_truncated"
