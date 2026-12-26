"""The summary fails and the list is over its limit: the old large tool outputs become references before any message leaves.

LCM-X worked such a list out already, but used it only when one of its summaries stood alone at the front. In every other
chat whole turns left, with outputs of thousands of tokens still in the list."""
import json
import subprocess
import sys
import time
from copy import deepcopy
from types import SimpleNamespace

import pytest

from hermes_lcm import survival_fit, tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from tests.test_real_host_bypass_cooldown_wire import HERMES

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
    def compact(rows, **more):
        other = Chat(tmp_path_factory.mktemp("today"))
        with monkeypatch.context() as patch:
            patch.setattr(LCMEngine, "_stub_large_tool_results_for_active_replay", lambda self, messages, write=True: messages)
            return other.compact(rows, **more), other
    return compact


def questions(rows):
    return [row["content"] for row in rows if row["role"] == "user" and row["content"].startswith("question")]


def contents(rows):
    """The name of its file aside, a reference says which output it stands for."""
    return [(row["role"], f"reference to {row['tool_call_id']}" if str(row["content"]).startswith(REFERENCE) else row["content"])
            for row in rows]


def references(rows):
    return [row["tool_call_id"] for row in rows if row["role"] == "tool" and str(row["content"]).startswith(REFERENCE)]


def whole(rows):
    return [row["tool_call_id"] for row in rows if row["role"] == "tool" and not str(row["content"]).startswith(REFERENCE)]


def long_turn(*sizes):
    """One question and all its tool steps: no whole turn can leave."""
    return [row for number, row in enumerate(turns(*sizes)) if number == 0 or row["role"] == "tool" or row.get("tool_calls")]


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


def compression_made_progress(orig_len, new_len, orig_tokens, new_tokens):
    """Hermes' own check after a compaction (agent/turn_context.py, the same in 1.0.2 to 1.1.0). A no stops the passes of
    the turn, and over the window it ends the turn with "start a new session"."""
    return new_len < orig_len or (orig_tokens > 0 and new_tokens < orig_tokens * 0.95)


@pytest.mark.skipif(HERMES is None, reason="no real Hermes runtime available")
def test_hermes_still_has_that_check():
    python, src = HERMES
    asked = [(9, 9, 100_000, 95_000), (9, 9, 100_000, 94_999), (9, 8, 100_000, 100_000), (9, 9, 0, 0)]
    code = f"from agent.turn_context import compression_made_progress as made; print([made(*a) for a in {asked}])"
    done = subprocess.run([python, "-c", code], cwd=src or None, capture_output=True, text=True, timeout=120, check=True)
    assert done.stdout.strip().splitlines()[-1] == str([compression_made_progress(*one) for one in asked])


@pytest.mark.parametrize("form", ["references are enough", "no turn can leave"])
def test_hermes_takes_it_as_progress_and_does_not_compact_again(chat, form, monkeypatch):
    from hermes_lcm import compaction
    monkeypatch.setattr(compaction, "_host_has_post_tool_reanchor", lambda: True)
    rows = turns(*MIXED) if form == "references are enough" else long_turn(*[8_000] * 3, *[1_900] * 39)
    out = chat.compact(rows)
    assert references(out) and compression_made_progress(len(rows), len(out), chat.size, chat.after)
    assert chat.engine._last_compression_made_progress  # what LCM-X tells Hermes itself
    assert not chat.engine.should_compress(chat.after)


def test_references_that_save_too_little_are_no_progress(chat):
    """One output of 2,100 tokens could go. The list stays as it was, instead of a change that Hermes calls no progress."""
    rows = long_turn(2_100, *[1_900] * 41)
    out = chat.compact(rows)
    assert THRESHOLD <= chat.size < WINDOW * 0.85
    assert out == rows


def test_the_log_and_the_status_say_it(chat, caplog):
    caplog.set_level("INFO")
    chat.compact(turns(*MIXED))
    line, = [record.getMessage() for record in caplog.records if "became references" in record.getMessage()]
    assert "no message left" in line and "survival fit applied" not in caplog.text
    status = json.loads(chat.engine.handle_tool_call("lcm_status", {}))["last_survival_fit"]
    assert status["dropped_rows"] == 0 and f": {status['references']} old tool outputs" in line


@pytest.mark.parametrize("restart", [False, True])
def test_a_reference_opens_the_whole_output(chat, restart):
    rows = turns(*MIXED)
    out = chat.compact(rows)
    if restart:
        chat.start()
        chat.engine.ingest([*deepcopy(out), *turns(10, start=len(MIXED))])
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
    assert chat.stored() == [*held, *contents(new)]


def test_a_child_session_stores_nothing_twice(chat):
    """With ``compression.in_place: false`` Hermes goes on in a new session. The store holds outputs of 12,000 characters
    and more as references itself, so the list before and after says the same to it: only the commit proof tells."""
    rows = turns(*MIXED)
    out = chat.compact(rows)
    assert references(out) and len(out) == len(rows)
    chat.engine.on_session_end("S", rows)  # Hermes hands over the list from before
    chat.engine.on_session_start("child", boundary_reason="compression", old_session_id="S", platform="telegram",
                                 conversation_id="conv", context_length=WINDOW)
    new = turns(10, start=len(MIXED))
    chat.engine.ingest([*deepcopy(out), *new])
    held = [(row["role"], row["content"]) for row in chat.engine._store.get_session_messages("child", limit=10_000)]
    assert held == contents(new)


def test_a_cut_starts_from_the_lighter_list(chat, today, caplog):
    """The references are not enough: fewer turns leave than before."""
    rows = turns(*[8_000, 1_900, 1_900, 1_900, 1_900] * 8, *[1_900] * 14)
    lighter = chat.engine._survival_measure(chat.engine._stub_large_tool_results_for_active_replay(rows))
    caplog.set_level("INFO")
    out = chat.compact(rows)
    assert f"tokens={lighter}->{chat.after - OVERHEAD}," in caplog.text  # the log names the size the cut started from
    before, _ = today(rows)
    assert references(out) and chat.after < THRESHOLD
    assert len(questions(before)) < len(questions(out)) < len(questions(rows))


def test_turns_leave_when_the_lighter_list_is_only_under_the_threshold(chat):
    """A list just under it would be compacted again with the next turn, and that waits for the summary model again."""
    rows = turns(*[8_000] * 3, *[1_900] * 39)
    lighter = chat.engine._stub_large_tool_results_for_active_replay(rows)
    assert LIMIT < chat.engine._survival_measure(lighter) < THRESHOLD - OVERHEAD
    out = chat.compact(rows)
    assert len(out) < len(rows) and chat.after - OVERHEAD <= LIMIT


@pytest.mark.parametrize("sizes", [[8_000] * 3 + [1_900] * 39, [8_000] + [1_900] * 39], ids=["window-at-risk", "over-the-threshold"])
def test_the_lighter_list_stays_when_no_turn_can_leave_it(chat, sizes):
    """Over the limit of the cut, but under the threshold."""
    rows = long_turn(*sizes)
    out = chat.compact(rows)
    assert len(out) == len(rows) and references(out)
    assert LIMIT < chat.after - OVERHEAD and chat.after < THRESHOLD, (chat.size, chat.after)


def test_a_list_that_stays_over_the_threshold_is_not_changed(chat):
    """Not yet at the limit of the window: LCM-X leaves such a list alone while the summary fails."""
    rows = long_turn(3_000, *[1_900] * 45)
    assert chat.compact(rows) == rows
    assert THRESHOLD < chat.size < WINDOW * 0.85


def test_references_alone_never_stand_at_or_over_the_threshold(chat, today):
    """They save 14 %, and no turn can leave: the list is made shorter as before."""
    rows = long_turn(*[8_000] * 2, *[1_900] * 42)
    out = chat.compact(rows)
    before, _ = today(rows)
    assert chat.size > WINDOW * 0.85
    assert contents(out) == contents(before) != contents(rows)


def test_the_second_pass_of_a_long_turn_drops_nothing_when_references_are_enough(chat, monkeypatch):
    monkeypatch.setattr(LCMEngine, "_count_pass_over_threshold", lambda *_: True)
    rows = long_turn(*[8_000] * 3, *[1_900] * 39)
    out = chat.compact(rows)
    assert references(out) and len(out) == len(rows)


def test_the_second_pass_of_a_long_turn_drops_fewer_steps(chat, today, monkeypatch):
    """Hermes allows a turn three compactions. From the second one on LCM-X drops the oldest finished steps (#3448)."""
    monkeypatch.setattr(LCMEngine, "_count_pass_over_threshold", lambda *_: True)
    rows = long_turn(*[1_900] * 20, *[8_000] * 3, *[1_900] * 30)
    out = chat.compact(rows)
    before, _ = today(rows)
    assert references(out) and chat.after - OVERHEAD <= LIMIT
    assert len(before) < len(out) < len(rows)


@pytest.mark.parametrize("rows", [turns(*MIXED), turns(*[8_000] * 3, *[1_900] * 40)], ids=["enough", "not-enough"])
def test_a_forced_compaction_after_a_refused_request_fits_under_it(chat, rows):
    """``/compress`` with Hermes' recovery mark may take the lighter list, too. Hermes asked for less than it had sent and
    for less than the threshold."""
    out = chat.compact(rows, force=True, bypass_cooldown=True)
    assert references(out) or len(out) < len(rows)
    assert chat.after - OVERHEAD <= LIMIT and chat.after < chat.size


def test_a_shortening_that_saves_nothing_is_references_alone(tmp_path, monkeypatch):
    """A small window and one long turn of short steps. The ordinary fit takes the lighter list, finds no row to shorten,
    and would hand it back: over the threshold, and without a commit proof."""
    monkeypatch.setitem(globals(), "THRESHOLD", 12_288)
    monkeypatch.setitem(globals(), "WINDOW", 16_384)
    monkeypatch.setitem(globals(), "OVERHEAD", 8_000)
    chat = Chat(tmp_path)
    rows = long_turn(2_100, *[90] * 58)
    lighter = chat.engine._survival_measure(chat.engine._stub_large_tool_results_for_active_replay(rows)) + OVERHEAD
    out = chat.compact(rows)
    assert THRESHOLD < WINDOW * 0.85 < lighter < chat.size, (chat.size, lighter)
    assert not references(out) or chat.after < THRESHOLD


def test_a_covered_turn_leaves_before_references_stand_alone(chat):
    """Over the threshold, but not over the window: only turns that a summary covers may leave. One can, and then there is
    room again; references alone would leave 500 tokens."""
    from hermes_lcm.dag import SummaryNode
    engine = chat.engine
    covered = [{"role": "user", "content": "question of the start", "timestamp": 1_789_000_000.0},
               {"role": "assistant", "content": words("answer", 6_000), "timestamp": 1_789_000_001.0}]
    rows = [*covered, *turns(6_600, *[1_900] * 37)]
    engine.ingest(rows)
    ids = engine._get_store_id_map_for_messages(rows)
    engine._dag.add_node(SummaryNode(session_id="S", depth=0, summary="The start.\nExpand for details about: the start",
                                     token_count=20, source_token_count=6_000, source_type="messages", created_at=1.0,
                                     source_ids=[ids[id(row)] for row in covered]))
    size = engine._survival_measure(rows) + OVERHEAD
    lighter = engine._survival_measure(engine._stub_large_tool_results_for_active_replay(rows))
    assert THRESHOLD < size < WINDOW * 0.85 and LIMIT < lighter < THRESHOLD - OVERHEAD, (size, lighter)
    out = engine._survival_fit(rows, rows, size, **engine._survival_fit_args(rows, size, "noop", False, automatic=True))
    assert references(out) == ["call-0"] and contents(out)[0] == ("user", "question 0")
    assert engine._survival_measure(out) <= LIMIT and engine._last_survival_fit["uncovered_rows"] == 0


def test_no_uncovered_turn_leaves_while_the_chat_is_under_the_window(chat):
    rows = turns(8_000, *[1_900] * 39)
    out = chat.compact(rows)
    assert THRESHOLD < chat.size < WINDOW * 0.85 and LIMIT < chat.after - OVERHEAD
    assert references(out) == ["call-0"] and questions(out) == questions(rows)


@pytest.mark.parametrize("reconcile", [False, True])
@pytest.mark.parametrize("sizes", [[8_000, 1_900, 1_900, 1_900, 1_900] * 8 + [1_900] * 14, [8_000] + [1_900] * 39, MIXED],
                         ids=["at-risk", "not-at-risk", "references-are-enough"])
def test_a_cursor_that_must_be_reconciled_is_seen_before_the_plan(chat, monkeypatch, sizes, reconcile):
    """Then not every row of the list is proven to be stored, and the plan has to know that. The lighter list has the same
    rows, so on its own it leaves the cursor as it was."""
    engine, seen = chat.engine, []
    rows = turns(*sizes)
    engine.ingest(rows)
    engine._ingest_cursor_needs_reconcile = reconcile
    cut = LCMEngine._survival_cut

    def watched(self, result, lead, budget, persisted, *args, **kwargs):
        seen.append(persisted)
        return cut(self, result, lead, budget, persisted, *args, **kwargs)
    monkeypatch.setattr(LCMEngine, "_survival_cut", watched)
    size = engine._survival_measure(rows) + OVERHEAD
    out = engine._survival_fit(rows, rows, size, **engine._survival_fit_args(rows, size, "noop", False, automatic=True))
    assert references(out) or len(out) < len(rows)
    assert set(seen) == ({not reconcile} if sizes is not MIXED else set())
    if len(out) == len(rows):
        assert (engine._ingest_cursor, engine._ingest_cursor_needs_reconcile) == (len(rows), reconcile)


@pytest.mark.parametrize("case", ["recovery", "exception", "error", "skipped-row"])
def test_where_the_list_itself_is_in_doubt_it_is_cut_as_before(chat, today, monkeypatch, case):
    """After the provider's own "too long" error, after an exception in the compaction or a summary that could not be
    saved, and in the first cut after a summary that skipped a stored row."""
    if case != "recovery":  # the fit alone, without the way there
        doubts = {"exception": {"after_exception": True}, "error": {}, "skipped-row": {"refit_without_omission": lambda rows: None}}

        def compress(self, messages, current_tokens):
            self.ingest(messages)
            self._last_compression_status = "error" if case == "error" else "noop"
            return self._survival_fit(messages, messages, current_tokens, case, **doubts[case])
        monkeypatch.setattr(LCMEngine, "compress", compress)
    rows, more = turns(*MIXED), {"bypass_cooldown": True} if case == "recovery" else {}
    out = chat.compact(rows, **more)
    before, _ = today(rows, **more)
    assert contents(out) == contents(before) != contents(rows)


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
    assert contents(out) == contents(before)


def test_an_output_whose_file_cannot_be_written_stays_whole(chat, today, monkeypatch):
    from hermes_lcm import engine as module
    monkeypatch.setattr(module, "maybe_externalize_tool_output", lambda *_, **__: None)
    rows = turns(*MIXED)
    before, _ = today(rows)
    out = chat.compact(rows)
    assert not references(out) and questions(out) == questions(before)
