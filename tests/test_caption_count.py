"""The finite count sees only a preview after the saved picture matches the original row."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from tests.test_evidence_is_the_persons_words import VACATIONS, compile_auto
from tests.test_issue_2989_picture_message_once import asked, opened, saved


@pytest.mark.parametrize("long, event", [(True, True), (False, True), (True, False)], ids=["cut", "intact", "unrelated"])
def test_a_count_cannot_certify_a_cut_picture_caption(tmp_path, long, event):
    words = "blue sky " * (50 if long else 1)
    middle = "I took a vacation to Oslo on 2023-09-03. " if event else "A fine sunset. "
    caption = words + middle + words.rstrip()
    parts = asked(caption, 1)
    picture = {"role": "user", "content": parts, "timestamp": 1_700_000_000.0}
    bali = {"role": "user", "content": "I took a vacation to Bali on 2023-10-19.", "timestamp": 1_700_000_900.0}
    with opened(tmp_path) as engine:
        engine.ingest([deepcopy(picture)])
    with opened(tmp_path) as engine:
        engine.ingest([dict(picture, content=saved(caption, 1)), bali])
        stub, plain = engine._store.get_session_messages("S")
        assert stub["content"].startswith("[Externalized payload: kind=media_payload")
        assert ("Oslo" in stub["content"]) is not long and plain["content"] == bali["content"]
        result = compile_auto(SimpleNamespace(engine=engine), [], VACATIONS)
        if long and event:
            assert not result["finite_coverage"] and result["computation"] is None, result["computation"]
            assert result["coverage_certificate"]["truncated"] and result["reason_code"] == "finite_scan_truncated"
        else:
            assert result["finite_coverage"] and result["coverage_certificate"]["distinct_keys"] == 1 + event
