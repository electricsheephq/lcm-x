"""The summary fails and the list is over its limit: the old large tool outputs become references before any message leaves.

LCM-X worked such a list out already, but used it only when one of its summaries stood alone at the front. In every other
chat whole turns left, with outputs of thousands of tokens still in the list."""
import json
import sys
import time
from copy import deepcopy
from types import SimpleNamespace

import pytest

from hermes_lcm import survival_fit, tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

WINDOW, OVERHEAD = 128_000, 17_000  # the model's window; Hermes' own prompt and tools
THRESHOLD = 96_000
LIMIT = int(THRESHOLD * 0.95) - OVERHEAD  # what the messages may take after a cut
REFERENCE = "[Externalized tool output:"


@pytest.fixture(autouse=True)
def no_summary(monkeypatch):
    """A summary model that is too slow: the first call uses up the time of the compaction."""
    real, ahead = time.monotonic, [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: real() + ahead[0])

    def call_llm(**_):
        ahead[0] += 130
        raise TimeoutError("Request timed out.")
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", SimpleNamespace(call_llm=call_llm))
    monkeypatch.setattr(tokens, "count_tokens", tokens._fallback_token_estimate)
    monkeypatch.setattr(survival_fit, "_host_estimate", tokens.count_messages_tokens)


def words(name, size):
    """About ``size`` tokens."""
    return (f"{name} " + "leaf branch root " * size)[:size * 4]


def turns(*sizes, start=0):
    """One turn for each number: a question, a tool output of that many tokens, an answer."""
    rows = []
    for number, size in enumerate(sizes, start):
        call = {"id": f"call-{number}", "type": "function", "function": {"name": "look", "arguments": "{}"}}
        for role, content, more in (
                ("user", f"question {number}", {}), ("assistant", "", {"tool_calls": [call]}),
                ("tool", words(f"output {number}", size), {"tool_call_id": f"call-{number}", "tool_name": "look"}),
                ("assistant", f"answer {number}", {})):
            rows.append({"role": role, "content": content, "timestamp": 1_790_000_000.0 + len(rows) + 10 * start, **more})
    return rows


class Chat:
    def __init__(self, folder, **config):
        self.folder, self.config = folder, config
        self.start()

    def start(self):
        self.engine = LCMEngine(config=LCMConfig(database_path=str(self.folder / "lcm.db"), **self.config), hermes_home=str(self.folder))
        self.engine.on_session_start("S", platform="telegram", conversation_id="conv", context_length=WINDOW, hermes_home=str(self.folder))
        assert self.engine.threshold_tokens == THRESHOLD

    def compact(self, rows, **more):
        self.size = self.engine._survival_measure(rows) + OVERHEAD
        out = self.engine.compress(deepcopy(rows), current_tokens=self.size, **more)
        self.after = self.engine._survival_measure(out) + OVERHEAD
        assert self.engine._last_compression_status != "compacted" and not self.engine._dag.get_session_nodes("S")
        return out

    def stored(self):
        return [(row["role"], row["content"]) for row in self.engine._store.get_session_messages("S", limit=10_000)]


@pytest.fixture
def chat(tmp_path):
    return Chat(tmp_path)


@pytest.fixture
def today(tmp_path_factory, monkeypatch):
    """The same list without the references."""
    def compact(rows):
        other = Chat(tmp_path_factory.mktemp("today"))
        with monkeypatch.context() as patch:
            patch.setattr(LCMEngine, "_stub_large_tool_results_for_active_replay", lambda self, messages, write=True: messages)
            return other.compact(rows), other
    return compact


def questions(rows):
    return [row["content"] for row in rows if row["role"] == "user" and row["content"].startswith("question")]


def references(rows):
    return [row["tool_call_id"] for row in rows if row["role"] == "tool" and str(row["content"]).startswith(REFERENCE)]


def whole(rows):
    return [row["tool_call_id"] for row in rows if row["role"] == "tool" and not str(row["content"]).startswith(REFERENCE)]


MIXED = [8_000] * 5 + [1_900] * 32  # over the limit of the window; an output under 2,000 tokens stays whole


def test_no_message_leaves_when_references_are_enough(chat, today):
    rows = turns(*MIXED)
    out = chat.compact(rows)
    assert chat.size > THRESHOLD > chat.after and chat.after - OVERHEAD <= LIMIT
    assert chat.after > THRESHOLD - chat.engine._config.leaf_chunk_tokens  # up to there #671 takes the list before any summary
    assert questions(out) == questions(rows) and len(out) == len(rows)
    assert references(out) and whole(out)[-1] == "call-36"  # the newest output stays whole
    before, _ = today(rows)
    assert len(questions(before)) < len(questions(rows)) and not references(before)


def test_a_reference_opens_the_whole_output(chat):
    rows = turns(*MIXED)
    out = chat.compact(rows)
    row = next(row for row in out if row.get("tool_call_id") == "call-0")
    assert row["content"].startswith(REFERENCE)
    ref = row["content"].rsplit("ref=", 1)[1].split("]")[0].split(";")[0].strip()
    text, offset = "", 0
    while True:
        page = json.loads(chat.engine.handle_tool_call("lcm_expand", {"externalized_ref": ref, "content_offset": offset}))
        text += page["content"]
        if not page.get("has_more") and page.get("next_content_offset") in (None, 0):
            break
        offset = page["next_content_offset"]
    assert text == rows[2]["content"]


def test_a_restart_stores_nothing_twice(chat):
    """The store holds an output of 8,000 tokens as a file, so its row says the reference before and after."""
    rows = turns(*MIXED)
    out = chat.compact(rows)
    chat.engine.on_session_start("S", boundary_reason="compression", old_session_id="S", platform="telegram", conversation_id="conv")
    held = chat.stored()
    assert len(held) == len(rows)
    chat.start()
    new = turns(10, start=len(MIXED))
    chat.engine.ingest([*deepcopy(out), *new])
    assert chat.stored() == [*held, *((row["role"], row["content"]) for row in new)]


def test_a_cut_starts_from_the_lighter_list(chat, today):
    """The references are not enough: fewer turns leave than before."""
    rows = turns(*[8_000, 1_900, 1_900, 1_900, 1_900] * 8, *[1_900] * 14)
    out = chat.compact(rows)
    before, _ = today(rows)
    assert references(out) and chat.after < THRESHOLD
    assert len(questions(before)) < len(questions(out)) < len(questions(rows))


def long_turn(*sizes):
    """One question and all its tool steps: no whole turn can leave."""
    return [row for number, row in enumerate(turns(*sizes)) if number == 0 or row["role"] == "tool" or row.get("tool_calls")]


def test_the_lighter_list_stays_when_no_turn_can_leave_it(chat, today):
    """Over the limit of the cut, but under the threshold."""
    rows = long_turn(*[8_000] * 3, *[1_900] * 39)
    out = chat.compact(rows)
    assert len(out) == len(rows) and references(out)
    assert LIMIT < chat.after - OVERHEAD and chat.after < THRESHOLD, (chat.size, chat.after)


def test_a_list_that_stays_over_the_threshold_is_not_changed(chat):
    """Not yet at the limit of the window: LCM-X leaves such a list alone while the summary fails."""
    rows = long_turn(3_000, *[1_900] * 45)
    assert chat.compact(rows) == rows
    assert THRESHOLD < chat.size < WINDOW * 0.85


@pytest.mark.parametrize("config", [{"large_output_active_replay_stubbing_enabled": False}, {"large_output_externalization_enabled": False}],
                         ids=["no-references", "no-files"])
def test_with_the_setting_off_turns_leave_as_before(tmp_path, today, config):
    rows = turns(*MIXED)
    before, _ = today(rows)
    assert questions(Chat(tmp_path, **config).compact(rows)) == questions(before)


def test_without_large_outputs_nothing_changes(chat, today):
    rows = turns(*[1_900] * 50)
    before, _ = today(rows)
    out = chat.compact(rows)
    assert [(row["role"], row["content"]) for row in out] == [(row["role"], row["content"]) for row in before]


def test_an_output_whose_file_cannot_be_written_stays_whole(chat, today, monkeypatch):
    from hermes_lcm import engine as module
    monkeypatch.setattr(module, "maybe_externalize_tool_output", lambda *_, **__: None)
    rows = turns(*MIXED)
    before, _ = today(rows)
    out = chat.compact(rows)
    assert not references(out) and questions(out) == questions(before)
