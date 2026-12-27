"""#3439: a pass that used ready leaves measures the list it hands back before it asks the model for more.

Large old tool results leave that list as references without any call. Before, the pass asked the model first and made them
references afterwards, so somebody waited for a summary that nobody needed."""
import copy
from types import SimpleNamespace

import pytest

from hermes_lcm import leaf_prep, survival_fit, tokens
from hermes_lcm.engine import LCMEngine
from tests.test_787_slice1_background_leaf_prep import _engine, _turn_end
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider

WINDOW, LARGE = 300_000, 49_000  # characters of a large result: about 12,000 tokens
LINE = 195_000  # with ready leaves a pass asks for nothing more from here on: 225,000 less a tenth of the window
MARK = "[Externalized tool output:"


def rows_of(turns, large):
    """``large``: the turns whose tool result has 49,000 characters."""
    rows = [{"role": "system", "content": "system prompt"}]
    for turn in range(turns):
        call = {"id": f"call-{turn}", "type": "function", "function": {"name": "read", "arguments": "{}"}}
        result = (f"result {turn} " + "leaf branch root " * 3_000)[:LARGE if turn in large else 900]
        rows += [{"role": "user", "content": f"question {turn} " + "alpha beta " * 3_000},
                 {"role": "assistant", "content": "", "tool_calls": [call]},
                 {"role": "tool", "content": result, "tool_call_id": call["id"], "tool_name": "read"},
                 {"role": "assistant", "content": f"answer {turn} " + "gamma delta " * 3_000}]
    return [{**row, "timestamp": 1_790_000_000.0 + at} for at, row in enumerate(rows)]


OUTSIDE = rows_of(12, (5, 6, 7, 8))  # ready leaves take the first turns; the large results stand behind them


@pytest.fixture
def start(tmp_path, provider):
    engines = []

    def make(view, *, ready=2, **settings):
        settings = {"background_leaf_prep_max_calls": ready, "background_leaf_prep_enabled": bool(ready),
                    "background_merge_prep_enabled": bool(ready), "proactive_recall_enabled": False, **settings}
        engine = _engine(tmp_path / str(len(engines)), window=WINDOW, large_output_externalization_enabled=True,
                         large_output_externalization_path=str(tmp_path / "files"),
                         large_output_active_replay_stubbing_enabled=True, depth_target_ratio=0.3,
                         leaf_chunk_tokens=8_000, fresh_tail_count=4, foreground_soft_seconds=150, foreground_hard_seconds=200, **settings)
        engines.append(engine)
        _turn_end(engine, view)
        assert len(leaf_prep.ready_chain(engine._store.db_path, "conv", 0)) == ready
        return engine
    yield make
    for engine in engines:
        engine.shutdown()


def calls_of(provider, engine, view, **options):
    before = provider.on("MainThread")
    out = engine.compress(view, current_tokens=options.pop("current_tokens", tokens.count_messages_tokens(view)), **options)
    return provider.on("MainThread") - before, out


def without_the_look(monkeypatch):
    monkeypatch.setattr(LCMEngine, "_fits_as_handed_back", lambda *_: False)


def test_no_call_when_the_large_results_leave_as_references(start, provider, monkeypatch, tmp_path):
    looks, build = [], LCMEngine._assemble_committed_compaction_context

    def built(self, *args, **options):
        rows = build(self, *args, **options)
        looks.extend([rows] if options.get("persist") is False and "choose_stub_replay" not in options else [])
        return rows
    monkeypatch.setattr(LCMEngine, "_assemble_committed_compaction_context", built)
    calls, out = calls_of(provider, start(OUTSIDE), OUTSIDE)
    assert calls == 0 and tokens.count_messages_tokens(out) <= LINE
    assert looks and looks[-1] == out  # what was measured is what is handed back
    results = [row["content"] for row in out if row["role"] == "tool"]
    assert sum(text.startswith(MARK) for text in results) == 4 and not any(len(text) == LARGE for text in results)
    files = "".join(path.read_text() for path in (tmp_path / "files").rglob("*.json"))
    assert all(row["content"] in files for row in OUTSIDE if row["role"] == "tool" and len(row["content"]) == LARGE)

    without_the_look(monkeypatch)
    assert calls_of(provider, start(OUTSIDE), OUTSIDE)[0] > 0


def same_as_without(start, provider, monkeypatch, view, *, ready=2, options=None, **settings):
    """The pass with the look and the pass without it: (calls, the list without the names of the files)."""
    def one():
        calls, out = calls_of(provider, start(view, ready=ready, **settings), view, **(options or {}))
        return calls, [row["content"] if not str(row["content"]).startswith(MARK) else MARK for row in out]
    now = one()
    without_the_look(monkeypatch)
    assert now == one()
    return now[0]


def test_it_asks_when_the_references_are_not_enough(start, provider, monkeypatch):
    assert same_as_without(start, provider, monkeypatch, rows_of(17, (5,))) > 0


@pytest.mark.parametrize("options", [{}, {"force": True}], ids=["automatic", "typed"])
def test_without_ready_leaves_nothing_changes(start, provider, monkeypatch, options):
    looked = []
    monkeypatch.setattr(LCMEngine, "_fits_as_handed_back", lambda *_: looked.append(1))
    calls_of(provider, start(OUTSIDE, ready=0), OUTSIDE, **options)
    assert not looked


def test_a_typed_compress_is_as_before(start, provider, monkeypatch):
    same_as_without(start, provider, monkeypatch, OUTSIDE, options={"force": True})


def test_hermes_own_count_decides_when_it_is_higher(start, provider, monkeypatch):
    count = tokens.count_messages_tokens
    monkeypatch.setattr(survival_fit, "_host_estimate", lambda rows: int(count(rows) * 1.6))
    options = {"current_tokens": int(count(OUTSIDE) * 1.6)}
    assert same_as_without(start, provider, monkeypatch, OUTSIDE, options=options) > 0


@pytest.mark.parametrize("more", [0, 10_000])
def test_what_hermes_adds_to_the_list_counts(start, provider, monkeypatch, more):
    """The system prompt and the tools: the list alone is at 192,081 tokens here, and the line is 195,000."""
    calls, _ = calls_of(provider, start(OUTSIDE), OUTSIDE, current_tokens=tokens.count_messages_tokens(OUTSIDE) + more)
    assert bool(calls) is bool(more)


def test_more_beside_the_list_than_half_the_window_counts_in_full(start, provider, monkeypatch):
    """200,000 tokens of system prompt and tools, or a host that counts the rows that much higher."""
    look, seen = LCMEngine._fits_as_handed_back, []

    def watched(self, state, line, recall):
        if not seen:
            much = copy.copy(state)
            much.observed_prompt_tokens = tokens.count_messages_tokens(state.host_messages) + 200_000
            seen.extend(look(self, much, 192_081 + more, 0) for more in (150_000, 199_999, 200_000))
        return False
    monkeypatch.setattr(LCMEngine, "_fits_as_handed_back", watched)
    calls_of(provider, start(OUTSIDE), OUTSIDE)
    assert seen == [False, False, True]


def test_the_room_for_a_recall_counts(start, provider, monkeypatch):
    look, seen = LCMEngine._fits_as_handed_back, []

    def watched(self, state, line, recall):
        seen.append((recall, look(self, state, line, 0), look(self, state, line, 10_000)))
        return look(self, state, line, recall)
    monkeypatch.setattr(LCMEngine, "_fits_as_handed_back", watched)
    calls_of(provider, start(OUTSIDE, proactive_recall_enabled=True, proactive_recall_budget_tokens=1_234), OUTSIDE)
    assert seen and seen[0] == (1_234, True, False)


def test_a_recovery_with_a_limit_of_its_own_never_looks(start):
    assert start(OUTSIDE)._fits_as_handed_back(SimpleNamespace(recovery_assembly_cap=50_000), 10**9, 0) is False


def test_a_cap_on_the_list_is_no_reason_to_stop(start, provider, monkeypatch):
    """A cap drops rows from the list. Rows that no summary has must not make the look say that it is enough."""
    look = LCMEngine._fits_as_handed_back

    def capped(self, *args):
        with monkeypatch.context() as patch:
            patch.setattr(self, "_effective_assembly_token_cap", lambda: 100_000)
            return look(self, *args)
    monkeypatch.setattr(LCMEngine, "_fits_as_handed_back", capped)
    assert same_as_without(start, provider, monkeypatch, rows_of(17, (5,))) > 0


@pytest.mark.parametrize("view", [OUTSIDE, rows_of(17, (5,))], ids=["enough", "not-enough"])
def test_the_look_writes_nothing(start, provider, monkeypatch, tmp_path, view):
    look, seen = LCMEngine._fits_as_handed_back, []

    def state_of(engine):
        rows = [engine._store.connection.execute(f"SELECT * FROM {table}").fetchall()
                for table in ("messages", "summary_nodes", "lcm_lifecycle_state")]
        memory = {name: value if isinstance(value, (str, int, float, tuple, type(None))) else (id(value), len(getattr(value, "__dict__", value)
                  if hasattr(value, "__dict__") or hasattr(value, "__len__") else "")) for name, value in vars(engine).items()}
        return rows, sorted((str(path), path.stat().st_mtime_ns) for path in (tmp_path / "files").rglob("*") if path.is_file()), memory

    def watched(self, *args):
        before = state_of(self)
        seen.append(look(self, *args))
        assert before[1] and state_of(self) == before
        return seen[-1]
    monkeypatch.setattr(LCMEngine, "_fits_as_handed_back", watched)
    calls_of(provider, start(view), view)
    assert seen and (view is not OUTSIDE or seen[0])
