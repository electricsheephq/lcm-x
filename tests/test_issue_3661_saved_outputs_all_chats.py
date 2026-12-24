"""#3661, #2518: Hermes' own lcm_grep finds text in the saved tool outputs of other chats, or says how far it looked."""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from hermes_lcm import tools
from tests.test_issue_2225_reader_payload_search import Archive, payload_hits

FACT = "relay pressure threshold tripped at quellenburg station"
ASK = "quellenburg threshold relay"  # another order than in the text


@pytest.fixture
def archive(tmp_path):
    archive = Archive(tmp_path / "store")
    archive.store.append("now", {"role": "user", "content": "hello again"})
    yield archive
    archive.close()


def grep(archive, current="now", raw=False, **args):
    engine = SimpleNamespace(_config=archive.config, _hermes_home=str(archive.home), _store=archive.store,
                             _dag=archive.dag, current_session_id=current)
    text = tools.lcm_grep({"query": ASK, "session_scope": "all", **args}, engine=engine)
    return text if raw else json.loads(text)


def output(fact=FACT, before=20_000, after=2_000):
    line = "a line of a build log without anything in it\n"
    return line * (before // len(line)) + fact + "\n" + line * (after // len(line))


@pytest.mark.parametrize("args", [{}, {"session_scope": "session", "session_id": "old"},
                                  {"content_scope": "externalized"}, {"content_scope": "both"}],
                         ids=["plain", "one-chat", "externalized", "both"])
def test_a_log_of_another_chat_is_found(archive, args):
    ref, content = archive.save("old", output())
    result = grep(archive, **args)
    hit, = payload_hits(result)
    assert (hit["ref"], hit["session_id"], hit["from_current_session"]) == (ref, "old", False)
    assert FACT in hit["snippet"] and hit["scan_truncated"] is False
    assert "partial" not in result and "retried" not in result
    assert result["externalized_scan"]["active_session_only"] is False


@pytest.mark.parametrize("current,scope", [("now", "all"), ("old", "session")])
def test_text_behind_512_kb_is_found(archive, current, scope):
    archive.save("old", output(before=900_000))
    result = grep(archive, current, session_scope=scope, **({"session_id": "old"} if scope == "session" else {}))
    hit, = payload_hits(result)
    assert FACT in hit["snippet"] and hit["byte_position"] > 512_000
    assert hit["from_current_session"] is (current == "old")


def test_a_search_that_finds_a_message_is_byte_identical_and_reads_no_file(archive, monkeypatch):
    archive.save("old", output())
    archive.store.append("old", {"role": "user", "content": "the relay at quellenburg has a threshold"})
    monkeypatch.setattr(tools, "_payload_first_look", lambda *_: pytest.fail("read a saved output"))
    plain = grep(archive, raw=True)
    assert json.loads(plain)["total_results"] == 1
    assert plain == grep(archive, raw=True, content_scope="history")


@pytest.mark.parametrize("args", [{"role": "user"}, {"time_from": 1.0}, {"source": "cli"}], ids=["role", "time", "source"])
def test_filters_that_saved_outputs_do_not_have_keep_the_old_answer(archive, args):
    archive.save("old", output())
    assert grep(archive, raw=True, **args) == grep(archive, raw=True, content_scope="history", **args)


def test_no_folder_keeps_the_old_answer(archive):
    archive.storage.rmdir()
    assert grep(archive, raw=True) == grep(archive, raw=True, content_scope="history")


def test_nothing_there_says_what_was_searched(archive):
    archive.save("old", output("no such thing"))
    result = grep(archive)
    assert result["total_results"] == 0 and "partial" not in result
    assert result["externalized_scan"]["scanned_files"] == result["externalized_scan"]["candidate_files"] == 1


def test_the_time_limit_is_told(archive, monkeypatch):
    archive.save("old", output())
    monkeypatch.setattr(tools, "_LCM_GREP_WIDE_PAYLOAD_SECONDS", 0.0)
    result = grep(archive)
    assert result["total_results"] == 0
    assert result["partial"]["reasons"] == ["time_cap"]
    assert (result["partial"]["payloads_searched"], result["partial"]["payloads_total"]) == (0, 1)


def test_a_file_past_the_size_cap_is_told(archive, monkeypatch):
    archive.save("old", output(before=3_000_000))
    monkeypatch.setattr(tools, "_LCM_GREP_WIDE_PAYLOAD_BYTES", 1024 * 1024)
    result = grep(archive)
    assert result["total_results"] == 0 and result["partial"]["reasons"] == ["prefix"]


@pytest.mark.parametrize("args", [{"exclude_session_ids": ["old"]}, {"session_scope": "session", "session_id": "now"}])
def test_chats_out_of_scope_stay_out(archive, args):
    archive.save("old", output())
    result = grep(archive, **args)
    assert not payload_hits(result) and "quellenburg station" not in json.dumps(result)


def test_the_excluded_current_chat_stays_out_and_the_others_are_searched(archive):
    archive.save("old", output())
    archive.save("now", output(FACT.replace("station", "depot")))
    hit, = payload_hits(grep(archive, exclude_current_session=True))
    assert hit["session_id"] == "old"


def test_a_file_of_another_store_and_a_link_stay_out(archive, tmp_path):
    ref, _ = archive.save("old", output("nothing"))
    payload = json.loads((archive.storage / ref).read_text())
    payload.update(session_id="never-in-this-store", content=output())
    (archive.storage / "20990101_000000_foreign.json").write_text(json.dumps(payload))
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({**payload, "session_id": "old"}))
    os.symlink(outside, archive.storage / "20990101_000001_link.json")
    result = grep(archive)
    assert result["total_results"] == 0 and "quellenburg station" not in json.dumps(result)
    assert result["partial"]["reasons"] == ["unreadable"]


@pytest.mark.parametrize("query,found", [
    ("quellenburg OR nowhere", True), ('"pressure threshold"', True), ('"threshold pressure"', False),
    ("quellen*", True), ("quellen relay", False), ("QUELLENBURG relay", True), ("café relay", True),
])
def test_the_first_look_never_hides_what_the_full_match_finds(archive, monkeypatch, query, found):
    archive.save("old", output(FACT + " beside the café"))
    result = grep(archive, query=query)
    assert bool(payload_hits(result)) is found
    monkeypatch.setattr(tools, "_payload_first_look", lambda *_: "parse")
    assert payload_hits(grep(archive, query=query)) == payload_hits(result)


def test_the_wider_retry_over_messages_still_runs_and_no_file_is_read_twice(archive, monkeypatch):
    archive.save("old", output("nothing"))
    store_id = archive.store.append("old", {"role": "user", "content": "the relay is fine"})
    seen, real = [], tools._payload_first_look
    monkeypatch.setattr(tools, "_payload_first_look", lambda path, *rest: seen.append(path) or real(path, *rest))
    result = grep(archive)
    assert [hit["store_id"] for hit in result["results"]] == [store_id] and result["retried"] == "any_term"
    assert len(seen) == 1 and result["externalized_scan"]["scanned_files"] == 1


def test_a_named_file_of_another_chat(archive):
    ref, _ = archive.save("old", output())
    assert payload_hits(grep(archive, content_scope="externalized", externalized_refs=[ref]))[0]["ref"] == ref
    assert "error" in grep(archive, content_scope="externalized", externalized_refs=["missing.json"])


def test_hybrid_search_takes_the_named_scope(archive):
    ref, _ = archive.save("old", output())
    assert payload_hits(grep(archive, mode="hybrid", content_scope="both"))[0]["ref"] == ref
    assert not payload_hits(grep(archive, mode="hybrid"))
