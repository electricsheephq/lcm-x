"""#3661, #2518: Hermes' own lcm_grep finds text in the saved tool outputs of other chats, or says how far it looked."""
from __future__ import annotations

import json
import os
import sqlite3
from types import SimpleNamespace

import pytest

from hermes_lcm import schemas, tools
from tests.test_issue_2225_reader_payload_search import Archive, payload_hits

FACT = "relay pressure threshold tripped at quellenburg station"
ASK = "quellenburg threshold relay"  # another order than in the text


@pytest.fixture
def archive(tmp_path, monkeypatch):
    # The shipped half second is for people who wait. A busy CI machine can pause longer than that in the middle of a look.
    monkeypatch.setattr(tools, "_LCM_GREP_WIDE_PAYLOAD_SECONDS", 30.0)
    archive = Archive(tmp_path / "store")
    archive.store.append("now", {"role": "user", "content": "hello again"})
    yield archive
    archive.close()


def grep(archive, current="now", raw=False, live_messages=None, **args):
    engine = SimpleNamespace(_config=archive.config, _hermes_home=str(archive.home), _store=archive.store,
                             _dag=archive.dag, current_session_id=current)
    text = tools.lcm_grep({"query": ASK, "session_scope": "all", **args}, engine=engine, live_messages=live_messages)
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


# From the two fresh readers of the first form.

def test_the_question_itself_in_the_current_chat_does_not_end_the_search(archive):
    ref, _ = archive.save("old", output())
    asked = archive.store.append("now", {"role": "user", "content": f"Which chat had {ASK} in its log?"})
    result = grep(archive)
    assert [hit.get("ref") or hit["store_id"] for hit in result["results"]] == [ref, asked]
    assert result["total_results"] == 2 and result["content_scope"] == "both"


@pytest.mark.parametrize("name", ["lcm_grep", "mcp_memory_lcm_recall"])
def test_an_earlier_answer_of_these_tools_does_not_count(archive, name):
    """Not as a message that ends the search, and not as a saved output of its own that takes the places."""
    ref, _ = archive.save("old", output())
    archive.store.append("another", {"role": "tool", "tool_name": name, "tool_call_id": "c1",
                                     "content": json.dumps({"query": ASK, "results": []})})
    for index in range(12):
        archive.store.append("another", {"role": "tool", "tool_name": name, "tool_call_id": f"d{index}",
                                         "content": json.dumps({"query": ASK, "results": [index, "x " * 7000]})})
    assert len(list(archive.storage.iterdir())) == 13
    assert [hit["ref"] for hit in payload_hits(grep(archive))] == [ref]
    assert len(payload_hits(grep(archive, content_scope="externalized", limit=20))) == 13


def test_another_tools_answer_does_end_the_search(archive):
    archive.save("old", output())
    archive.store.append("another", {"role": "tool", "tool_name": "terminal", "content": f"exit 1: {ASK}",
                                     "tool_call_id": "c1"})
    assert not payload_hits(grep(archive))


@pytest.mark.parametrize("limit,files,messages", [(10, 5, 5), (6, 3, 3), (2, 2, 0)])
def test_a_file_does_not_cost_the_messages_of_the_wider_retry(archive, limit, files, messages):
    for index in range(5):
        archive.save(f"old-{index}", output(f"{FACT} {index}"))
        archive.store.append("another", {"role": "user", "content": f"the relay number {index} at quellenburg"})
    before = grep(archive, content_scope="history", limit=limit)["results"]
    result = grep(archive, limit=limit)
    # files alone hold every word as typed, so nothing on such a page comes from the wider search
    assert result.get("retried") == ("any_term" if messages else None) and result["total_results"] == 10
    assert [hit["type"] for hit in result["results"]] == ["externalized"] * files + ["message"] * messages
    assert result["results"][files:] == before[:messages]


def test_naming_the_chat_reads_its_files_first_and_counts_no_others(archive, monkeypatch):
    ref, _ = archive.save("old", output(), created_at=1.0)
    for index in range(4):
        archive.save(f"newer-{index}", output("nothing"), name=f"20990101_00000{index}_x.json")
    looked, real = [], tools._payload_first_look
    monkeypatch.setattr(tools, "_payload_first_look", lambda path, *rest: looked.append(path.name) or real(path, *rest))
    result = grep(archive, session_scope="session", session_id="old")
    assert looked[0] == ref == payload_hits(result)[0]["ref"]
    assert result["externalized_scan"]["scanned_files"] == 1
    assert result["externalized_scan"]["rejected_session_mismatch"] == 4
    grep(archive)
    assert looked[5].startswith("2099")


def test_a_header_that_names_a_foreign_chat_first_is_left_to_the_parser(archive):
    ref, _ = archive.save("old", output())
    payload = json.loads((archive.storage / ref).read_text())
    (archive.storage / ref).write_text(json.dumps({"metadata": {"session_id": "foreign"}, **payload}))
    assert payload_hits(grep(archive, session_scope="session", session_id="old"))[0]["ref"] == ref


def test_the_response_cap_is_told(archive, monkeypatch):
    archive.save("old", output())
    monkeypatch.setattr(tools, "_LCM_GREP_RESPONSE_CHAR_CAP", 10)
    assert grep(archive)["partial"]["reasons"] == ["response_cap"]


@pytest.mark.parametrize("fact", [FACT.upper(), FACT.replace("relay", "RELAY"), FACT.replace("trip", "tr\u0131p")])
def test_upper_case_logs_are_found(archive, fact):
    archive.save("old", output(fact))
    assert payload_hits(grep(archive))


def test_a_turkish_capital_is_found_as_the_match_finds_it(archive):
    archive.save("old", output("\u0130STANBUL hatt\u0131 kesildi"))
    assert payload_hits(grep(archive, query="istanbul kesildi"))


def test_the_time_limit_holds_inside_a_big_file(archive, monkeypatch):
    archive.save("old", output(before=3_000_000))
    clock = iter([0.0, 0.0, 0.0] + [1.0] * 50)
    real = tools._payload_first_look
    monkeypatch.setattr(tools, "_payload_first_look", lambda path, words, deadline, wanted: (
        monkeypatch.setattr(tools.time, "monotonic", lambda: next(clock)), real(path, words, 0.5, wanted))[1])
    assert grep(archive)["partial"]["reasons"] == ["time_cap"]


def test_a_folder_outside_the_profile_is_not_read_and_told(archive, tmp_path):
    archive.save("old", output())
    outside = tmp_path / "elsewhere"
    archive.storage.rename(outside)
    archive.config.large_output_externalization_path = str(outside)
    result = grep(archive)
    assert not payload_hits(result) and result["partial"]["reasons"] == ["containment"]


def test_a_folder_that_cannot_be_listed_is_told(archive, monkeypatch):
    archive.save("old", output())
    monkeypatch.setattr(tools.os, "scandir", lambda path: (_ for _ in ()).throw(PermissionError(path)))
    assert grep(archive)["partial"]["reasons"] == ["unreadable"]


@pytest.mark.parametrize("broken", ["search", "has_session_messages"])
def test_a_failing_store_never_costs_the_answer(archive, monkeypatch, broken):
    archive.save("old", output())
    message = archive.store.append("another", {"role": "user", "content": "the relay is fine"})

    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")
    if broken == "has_session_messages":
        real = archive.store.has_session_messages
        monkeypatch.setattr(archive.store, broken, lambda sid: fail() if sid == "old" else real(sid))
        result = grep(archive)
        assert [hit["store_id"] for hit in result["results"]] == [message]
        assert result["partial"]["reasons"] == ["unreadable"]
    else:
        monkeypatch.setattr(archive.store, broken, fail)
        result = grep(archive)
        assert "database is locked" in result["message_search_error"] and "externalized_scan" not in result


def test_a_named_link_is_an_error(archive, tmp_path):
    ref, _ = archive.save("old", output())
    os.symlink(archive.storage / ref, archive.storage / "link.json")
    assert "symlink" in grep(archive, content_scope="externalized", externalized_refs=["link.json"])["error"]


def test_the_readers_text_does_not_name_hermes_rule():
    from hermes_lcm import mcp_reader, schemas
    reader = next(tool for tool in mcp_reader.tool_definitions(set()) if tool["name"] == "lcm_grep")
    assert schemas.SAVED_OUTPUTS_DESCRIPTION in schemas.LCM_GREP["description"]
    assert schemas.SAVED_OUTPUTS_DESCRIPTION not in reader["description"]


def test_naming_the_chat_reaches_its_files_behind_the_folder_cap(archive, monkeypatch):
    ref, _ = archive.save("old", output(), created_at=1.0)
    for index in range(4):
        archive.save(f"newer-{index}", output("nothing"), name=f"20990101_00000{index}_x.json")
    monkeypatch.setattr(tools, "_LCM_GREP_EXTERNALIZED_DISCOVERY_CAP", 2)
    assert not payload_hits(grep(archive))
    result = grep(archive, session_scope="session", session_id="old")
    assert payload_hits(result)[0]["ref"] == ref and result["partial"]["reasons"] == ["discovery_cap"]


def test_a_failing_look_at_a_tool_row_keeps_the_messages(archive, monkeypatch):
    row = archive.store.append("another", {"role": "tool", "tool_name": "terminal", "content": f"exit 1: {ASK}",
                                           "tool_call_id": "c1"})
    archive.save("old", output())

    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(archive.store, "get", fail)
    assert [hit["store_id"] for hit in grep(archive)["results"]] == [row]


def test_a_caller_cannot_set_the_private_switch(archive):
    archive.store.append("another", {"role": "tool", "tool_name": "lcm_grep", "tool_call_id": "c1",
                                     "content": json.dumps({"query": ASK, "results": ["x " * 7000]})})
    assert payload_hits(grep(archive, content_scope="externalized", _skip_own_answers=True))


def test_a_model_that_writes_out_every_declared_default_finds_it_too(archive):
    ref, _content = archive.save("old", output())
    properties = schemas.LCM_GREP["parameters"]["properties"]
    declared = {name: spec["default"] for name, spec in properties.items() if "default" in spec}
    assert len(declared) > 3
    result = grep(archive, **{**declared, "session_scope": "all"})
    assert [hit["ref"] for hit in payload_hits(result)] == [ref]
    assert not payload_hits(grep(archive, content_scope="history")), "asking for the history alone still reads no file"


@pytest.mark.parametrize("query, message, file, reads_files", [
    ("東京 予算", "東京旅行", "東京 予算 50000円", True),  # one of the two words
    ("부산 예산", "부산 여행", "부산 예산 50000원", True),
    ("東京 予算", "東京旅行の予算", "東京 予算 50000円", False),  # both
    ("東京 OR 予算", "東京旅行", "東京 予算 50000円", False),  # either was asked for
    ("(東京 OR 大阪) 予算", "東京の予算", "東京 予算 50000円", False),
    ("東京 NOT 予算", "東京旅行", "東京 予算 50000円", False),
    ("launch 🚀", "a rocket 🚀", "launch 🚀 at noon", True),
    ("launch 🚀", "launch is on Monday", "launch 🚀 at noon", True),
    ("LAUNCH 🚀", "our launch: 🚀", "launch 🚀 at noon", False),
    ('"東京 予算" 旅行', "予算と東京の旅行", '"東京 予算" 旅行 50000円', True),  # the phrase is not in it
    ('"東京 予算" 旅行', "旅行の東京 予算", '"東京 予算" 旅行 50000円', False),
    ("東京 予*", "東京旅行の予定", "東京 予* 50000円", False),
])
def test_one_of_several_words_in_a_message_does_not_keep_the_files_closed(archive, query, message, file, reads_files):
    """A search with Chinese, Japanese, Korean or emoji finds messages with any of the words."""
    ref, _content = archive.save("old", output(file))
    archive.store.append("other", {"role": "user", "content": message})
    result = grep(archive, query=query)
    assert any(hit.get("type") == "message" and hit["session_id"] == "other" for hit in result["results"])
    assert [hit["ref"] for hit in payload_hits(result)] == ([ref] if reads_files else [])
    assert ("externalized_scan" in result) is reads_files
    if not {"OR", "NOT"}.intersection(query.split()):  # in these scripts a file matches only the words as typed
        assert [hit["ref"] for hit in payload_hits(grep(archive, query=query, content_scope="externalized"))] == [ref]
