"""Credit a prepared summary for the rows Hermes still shows, through successive real passes."""

import random

import pytest

from hermes_lcm import leaf_prep, tokens
from tests.test_787_slice1_background_leaf_prep import _engine, _frontier, _leaf_sources, _turn_end
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider
from tests.test_issue_605_foreground_budget import clock as clock
from tests.test_issue_671_stub_first_exit import STUB, tool_pair
from tests.test_many_filed_results_in_a_piece import _ids


def _key(row):
    if row["role"] == "tool":
        return row["tool_call_id"]
    if row.get("tool_calls"):
        return "call-" + row["tool_calls"][0]["id"]
    return row["content"].split(" ", 1)[0]


class Chat:
    def __init__(self, path, *, system, mode, window=100_000, chunk=8_000, filed=False, **settings):
        self.mode = mode
        self.options = dict(window=window, leaf_chunk_tokens=chunk, fresh_tail_count=4, embeddings_enabled=False,
                            large_output_externalization_enabled=True, large_output_active_replay_stubbing_enabled=True,
                            large_output_externalization_threshold_chars=12_000 if filed else 1_000_000,
                            large_output_externalization_path=str(path / "payloads"), **settings)
        self.engine = _engine(path, **self.options)
        self.view = [{"role": "system", "content": "system prompt"}] if system else []
        self.original = list(self.view)
        self.turns = 0

    def turn(self, result, answer):
        n = self.turns
        rows = [{"role": "user", "content": f"ask-{n} read this"},
                *tool_pair(f"result-{n}", f"result-{n} " + "red " * result),
                {"role": "assistant", "content": f"answer-{n} " + "sky " * answer}]
        if self.mode != "none":
            for row in rows:
                row["message_uid"] = "uid-" + _key(row)
        self.original.extend(rows)
        self.view.extend(rows)
        self.turns += 1
        return tokens.count_messages_tokens(rows)

    def compact(self):
        engine, view = self.engine, self.view
        before = tokens.count_messages_tokens(view)
        out = engine.compress(view, current_tokens=before)
        assert out and tokens.count_messages_tokens(out) < before
        listed = "\n".join(row.get("content") or "" for row in out)
        assert view[-4]["content"] in listed and view[-1]["content"] in listed
        for node in engine._summary_frontier_nodes():
            assert f"node {node.node_id})]" in listed
        calls = [call["id"] for row in out for call in row.get("tool_calls", [])]
        results = [row["tool_call_id"] for row in out if row["role"] == "tool"]
        assert calls == results and len(set(calls)) == len(calls)
        for i, row in enumerate(out):
            if row["role"] == "tool":
                assert i and out[i - 1]["tool_calls"][0]["id"] == row["tool_call_id"]
        stored = engine._store.get_session_messages("S", limit=100_000)
        assert [_key(row) for row in stored] == [_key(row) for row in self.original]
        covered = [sid for group in _leaf_sources(engine) for sid in group]
        assert len(covered) == len(set(covered))
        visible = set(results)
        for row in stored:
            if row["store_id"] not in covered:
                if row["role"] == "tool" or row.get("tool_calls"):
                    assert _key(row).removeprefix("call-") in visible
                else:
                    assert row["content"] in listed
        self.view = out


@pytest.mark.parametrize("mode", ["none", "off", "shadow", "on"])
@pytest.mark.parametrize("shape", ["marks", "full", "mixed", "restart"])
def test_prepares_just_through_the_prompt_target(tmp_path, monkeypatch, provider, mode, shape):
    _ids(tmp_path, monkeypatch, mode)
    chat = Chat(tmp_path, system=mode in ("off", "on"), mode=mode, filed=shape == "full")
    try:
        for step in range({"full": 0, "mixed": 1}.get(shape, 2)):
            while tokens.count_messages_tokens(chat.view) < chat.engine.threshold_tokens:
                chat.turn(5_500 if shape == "mixed" else 4_000, 1_700)
            if shape == "restart" and step == 0:
                _turn_end(chat.engine, chat.view)
                ready = leaf_prep.ready_chain(chat.engine._store.db_path, "conv", 0)
                assert ready
            chat.compact()
            assert chat.engine._last_stub_first_exit and not _leaf_sources(chat.engine)
            if shape == "restart" and step == 0:
                chat.engine.shutdown()
                monkeypatch.setattr(leaf_prep, "_LEAF_PREP", leaf_prep._LeafPrep())
                chat.engine = _engine(tmp_path, **chat.options)
                assert leaf_prep.ready_chain(chat.engine._store.db_path, "conv", 0) == ready
        engine = chat.engine
        while tokens.count_messages_tokens(chat.view) < engine.threshold_tokens:
            chat.turn(300 if shape in ("marks", "restart") else 4_000, 1_700)
        _turn_end(engine, chat.view)
        chain = leaf_prep.ready_chain(engine._store.db_path, "conv", 0)
        by_key = {_key(row): row for row in chat.view}
        stored = {row["store_id"]: row for row in engine._store.get_session_messages("S", limit=100_000)}
        # Count independently, by the covered rows in the host list, even for a piece kept over a restart.
        savings, forms = [], set()
        for leaf in chain:
            shown = [by_key[_key(stored[sid])] for sid in leaf.covered_store_ids]
            forms.update(row["content"].startswith(STUB) for row in shown if row["role"] == "tool")
            savings.append(tokens.count_messages_tokens(shown) - leaf.summary_tokens)
        need = tokens.count_messages_tokens(chat.view) - (engine.threshold_tokens - 16_000) + 8_000
        if shape in ("marks", "restart"):
            # Each original turn nearly filled a chunk. Counting the mark to choose its end would join turns.
            assert all(len(leaf.covered_store_ids) == 4 for leaf in chain)
        assert sum(savings[:-1]) < need <= sum(savings), (need, savings)
        assert forms == ({"full": {False}, "mixed": {True, False}}.get(shape, {True}))
        chat.compact()
    finally:
        chat.engine.shutdown()


def test_missing_or_reused_call_ids_cannot_pay_for_a_piece(tmp_path, provider):
    chat = Chat(tmp_path, system=False, mode="none")
    try:
        for _ in range(22):
            chat.turn(4_000, 1_700)
        engine = chat.engine
        engine.ingest(chat.view)
        # A partial history and a repeated id are both ambiguous. Neither warrants full credit.
        history = [row for row in chat.view if row.get("role") != "tool"]
        for row in chat.view[2::8]:
            history.extend([row, {**row, "content": "other result"}])
        engine.last_prompt_tokens = engine.threshold_tokens
        engine._prepare_leaves_after_turn(history)
        assert leaf_prep._LEAF_PREP.wait_idle(60)
        chain = leaf_prep.ready_chain(engine._store.db_path, "conv", 0)
        assert len(chain) == 14  # 24,000 needed, about 1,720 per turn without its tool result
    finally:
        chat.engine.shutdown()


@pytest.mark.parametrize("seed", range(40))
def test_five_compactions_keep_every_turn(tmp_path, monkeypatch, provider, clock, seed):
    rng = random.Random(seed)
    window = (200_000, 300_000, 1_000_000)[seed % 3]
    every = (1, 3)[seed // 3 % 2]
    mode = ("none", "off", "shadow", "on")[seed // 2 % 4]
    _ids(tmp_path, monkeypatch, mode)
    chat = Chat(tmp_path, system=bool(seed % 2), mode=mode, window=window, chunk=24_000,
                background_leaf_prep_enabled=True, background_merge_prep_enabled=True,
                depth_target_ratio=0.33, context_threshold=0.80,
                background_leaf_prep_max_calls=8)
    engine = chat.engine
    provider.result = lambda prompt: (
        f"Summary {len(provider.calls)}. " + "old " * 1_700 + "\nExpand for details about: turns"
    )
    prep = leaf_prep._LEAF_PREP
    history, merges = [], []
    try:
        for _ in range(5):
            size = tokens.count_messages_tokens(chat.view)
            while size < engine.threshold_tokens:
                large = chat.turns % every == 0
                result = rng.randint(4_000, 9_000) if large else rng.randint(40, 400)
                size += chat.turn(result, rng.randint(1_500, 4_000))
            _turn_end(engine, chat.view)
            chat.compact()
            made, used = prep.counters["prepared"], prep.counters["promoted"]
            left = len(leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine)))
            merges.append(sum(node.depth > 0 for node in engine._dag.get_session_nodes("S", limit=10_000)))
            history.append((provider.on("MainThread"), made, used, made - used - left, provider.on("lcm-leaf-prep")))
            assert 0 <= left <= 32 and made >= used + left
            # At least ten minutes of turns between crossings.
            if len(history) < 5:
                clock.offset += 601
        print("draw", seed, window, every, history)
        print("merges", seed, merges, "turns", chat.turns)
    finally:
        engine.shutdown()
