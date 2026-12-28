"""The summary that fits best takes the place of the lowest other summary on the page; messages keep theirs."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import hermes_lcm.tools as lcm_tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.retrieval_core import swap_in_best_summary
from hermes_lcm.store import MessageStore

DAY = 24 * 3600.0
NOW = 400 * DAY


def _entries(text):
    """"1 2 B" is message 1, message 2 and summary "B"."""
    return [{"hit": {"store_id": int(name)} if name.isdigit() else {"node_id": name}} for name in text.split()]


def _names(entries):
    return " ".join(str(entry["hit"].get("node_id") or entry["hit"]["store_id"]) for entry in entries)


ARMS = {"summary": [{"node_id": "B"}, {"node_id": "x"}, {"node_id": "y"}]}


@pytest.mark.parametrize("before, limit, after", [
    ("x 1 y 2 3 B", 4, "x 1 B 2 3 y"),  # the lowest other summary goes
    ("x 1 2 3 4 5 B 6", 4, "B 1 2 3 4 5 x 6"),
    ("1 2 x B 3", 3, "1 2 B x 3"),
    ("x B", 1, "B x"),
])
def test_only_summaries_change_places(before, limit, after):
    ordered = _entries(before)
    assert _names(swap_in_best_summary(ordered, ARMS, limit)) == after
    assert _names(ordered) == before


@pytest.mark.parametrize("before, arms", [
    ("1 B x 2 3", ARMS),  # already on the page
    ("1 2 3 4 B x", ARMS),  # no other summary on the page
    ("1 x 2 3 4", ARMS),  # the best one was folded away before
    ("1 x 2 3 4", {"summary": [{"store_id": 4}]}),  # answer mode: source messages, no summaries
    ("1 2 3 4 5", {"fts": [{"store_id": 1}]}),  # words only
])
def test_nothing_moves(before, arms):
    ordered = _entries(before)
    assert swap_in_best_summary(ordered, arms, 4) is ordered


@pytest.fixture
def recall(tmp_path, monkeypatch):
    """Ten old messages both searches find, an old best summary, three fresh weaker ones."""
    config = LCMConfig(database_path=str(tmp_path / "recall.db"), embeddings_enabled=True,
                       embedding_provider="mock", embedding_model="mock-model")
    store, dag = MessageStore(config.database_path, ingest_protection_config=config), SummaryDAG(config.database_path)
    names, messages, summaries = {}, [], []
    for index in range(10):
        text = f"kanban dashboard sprint note {index}"
        store_id = store.append(f"chat-{index}", {"role": "user", "content": text})
        store._conn.execute("UPDATE messages SET timestamp = ? WHERE store_id = ?", (NOW - 300 * DAY, store_id))
        names["message", store_id] = str(index)
        messages.append({"kind": "message_excerpt", "store_id": store_id, "session_id": f"chat-{index}", "timestamp": NOW - 300 * DAY,
                         "snippet": text, "content_offset": 0, "from_current_session": False, "expand_hint": "Expand"})
    store._conn.commit()
    for name, when in (("B", NOW - 300 * DAY), ("x", NOW), ("y", NOW), ("z", NOW)):
        node = dag.add_node(SummaryNode(session_id=f"chat-{name}", depth=0, summary=f"summary {name}", token_count=5, source_token_count=9,
                                        source_ids=[], source_type="messages", created_at=when, earliest_at=when, latest_at=when, expand_hint="Expand"))
        names["node", node] = name
        summaries.append({"kind": "summary", "node_id": node, "session_id": f"chat-{name}", "timestamp": when, "snippet": f"summary {name}",
                          "from_current_session": False, "expand_hint": "Expand"})
    monkeypatch.setattr(lcm_tools, "_lcm_recall_summary_arm", lambda *_a, **_k: ([dict(s) for s in summaries], "full", 4, 4, [], None))
    monkeypatch.setattr(lcm_tools, "_lcm_recall_chunk_arm", lambda *_a, **_k: ([dict(m) for m in messages], "full", 10, 10))
    provider = SimpleNamespace(provider_id="mock", model_id="mock-model", dim=2, last_usage_tokens=1, embed_query=lambda _text: [1.0, 0.0])
    monkeypatch.setattr(lcm_tools, "resolve_provider", lambda _config: provider)
    monkeypatch.setattr(lcm_tools.time, "time", lambda: NOW)
    engine = SimpleNamespace(_config=config, _store=store, _dag=dag, _hermes_home=str(tmp_path), current_session_id="chat-now")

    def ask(live=None, **args):
        raw = lcm_tools.lcm_recall({"query": "kanban dashboard sprint", "scope_bias": 0.0, "limit": 8, **args}, engine=engine,
                                   **({"live_messages": live} if live else {}))
        payload = json.loads(raw)
        return [names["node", h["node_id"]] if h.get("node_id") else names["message", h["store_id"]] for h in payload["hits"]], payload

    yield SimpleNamespace(ask=ask, config=config, patch=monkeypatch, engine=engine, messages=messages, names=names)
    dag.close()
    store.close()


def _off(recall):
    recall.patch.setattr(lcm_tools, "swap_in_best_summary", lambda ordered, *_a: ordered)


@pytest.mark.parametrize("anchor", [True, False])
def test_the_best_summary_replaces_the_weakest_and_messages_stay(recall, anchor):
    recall.config.recall_fts_anchor = anchor
    now, payload = recall.ask()
    _off(recall)
    before, main = recall.ask()
    assert "B" not in before and {"x", "y", "z"} <= set(before)
    lowest = max(before.index(name) for name in "xyz")
    assert now == before[:lowest] + ["B"] + before[lowest + 1:]
    assert payload["provenance"].get("fts_anchor") == main["provenance"].get("fts_anchor")


def test_the_protected_word_hit_and_the_best_summary_both_stay(recall):
    """The page is a x b y before the anchor puts the best word hit in the last place; the swap must come after it."""
    recall.config.embeddings_enabled = False
    word = recall.ask()[0][0]
    recall.config.embeddings_enabled = True
    others = [m for m in recall.messages if m["snippet"].split()[-1] != word]
    recall.config.recall_arm_weights = {"fts": 0.0001, "summary": 1.0, "chunk": 1.97}
    recall.patch.setattr(lcm_tools, "_lcm_recall_chunk_arm", lambda *_a, **_k: ([dict(m) for m in others], "full", 9, 9))
    now, payload = recall.ask(limit=4)
    assert payload["provenance"]["fts_anchor"]["fired"] is True
    first, second = (m["snippet"].split()[-1] for m in others[:2])
    assert now == [first, "B", second, word]


def test_messages_the_model_still_reads_stay_last(recall):
    live = [{"role": "user", "content": f"kanban dashboard sprint live {index}"} for index in range(2)]
    found = []
    for index, message in enumerate(live):
        store_id = recall.engine._store.append("chat-now", message)
        recall.names["message", store_id] = f"live{index}"
        found.append({**recall.messages[0], "store_id": store_id, "session_id": "chat-now", "timestamp": NOW, "snippet": message["content"]})
    recall.patch.setattr(lcm_tools, "_lcm_recall_chunk_arm", lambda *_a, **_k: ([dict(m) for m in found + recall.messages], "full", 12, 12))
    assert {"live0", "live1"} <= set(recall.ask()[0])  # they come first when the host does not say what the model reads
    page, everything = recall.ask(live)[0], recall.ask(live, limit=25)[0]
    _off(recall)
    before = recall.ask(live)[0]
    assert "B" in page and "B" not in before and not {"live0", "live1"} & set(page)
    assert [name for name in page if name.isdigit()] == [name for name in before if name.isdigit()]
    assert [name.isdigit() for name in page] == [name.isdigit() for name in before]
    assert len(everything) == 16 and set(everything[-2:]) == {"live0", "live1"}


@pytest.mark.parametrize("settings, args", [
    ({}, {"detail": "answer_ready"}),
    ({"recall_reference_strict": False}, {"detail": "answer_ready"}),
    ({}, {"min_sessions": 3}),
    ({"recall_min_sessions": 8}, {}),
    ({"recall_later_statements": 1}, {}),
    ({"recall_extra_entries": 4}, {}),
])
def test_modes_that_choose_messages_by_what_is_shown_stay_as_they_were(recall, settings, args):
    assert "B" in recall.ask()[0]
    for name, value in settings.items():
        setattr(recall.config, name, value)
    now = recall.ask(**args)[0]
    _off(recall)
    assert now and now == recall.ask(**args)[0]


@pytest.mark.parametrize("kwargs, args", [
    ({"fts_anchor": False}, {}),  # proactive recall
    ({"delivery_unit": "session"}, {}),
    ({}, {"include": "verbatim"}),
])
def test_other_calls_do_not_swap(recall, kwargs, args):
    moved = []
    real = lcm_tools.swap_in_best_summary

    def spy(ordered, *rest):
        after = real(ordered, *rest)
        moved.append(after is not ordered)
        return after

    recall.patch.setattr(lcm_tools, "swap_in_best_summary", spy)
    recall.ask()
    assert moved == [True]
    raw = lcm_tools.lcm_recall({"query": "kanban dashboard sprint", "scope_bias": 0.0, "limit": 8, **args}, engine=recall.engine, **kwargs)
    assert "error" not in json.loads(raw) and True not in moved[1:]
