"""#1188 unit 1: read-only anchor windows and recall continuation."""
import json
from pathlib import Path

import pytest

from hermes_lcm import tools
from tests import test_lcm_recall

recall_engine = test_lcm_recall.recall_engine

GOLDEN = Path(__file__).with_name('fixtures') / 'recall_anchor_main_golden.json'


@pytest.fixture
def orchard(recall_engine, monkeypatch):
    e = recall_engine
    e._config.embeddings_enabled = False
    monkeypatch.setattr(tools.time, 'time', lambda: 1700000000.0)
    for sid in ('a', 'b', 'c'):
        e._store.append(sid, {'role': 'user', 'content': 'orchard café 🍎', 'timestamp': 1})
    return e


def outputs(e):
    return {**{detail: tools.lcm_recall({'query': 'orchard', 'detail': detail}, engine=e)
               for detail in ('snippets', 'answer_ready')},
            'load_session': tools.lcm_load_session({'session_id': 'a'}, engine=e)}


def test_default_output_bytes(orchard):
    # This control is captured on b1768887 before product edits.
    assert outputs(orchard) == json.loads(GOLDEN.read_text())['outputs']


def test_anchor_window_clamps_ownership_and_cursor(orchard, monkeypatch):
    e = orchard
    ids = []
    for i in range(100):
        # Host timestamps within the trusted range drive the time filter.
        monkeypatch.setattr(tools.time, 'time', lambda i=i: float(1_700_000_000 + i))
        ids.append(e._store.append('window', {'role': 'user', 'content': f'row {i}',
                                              'timestamp': 1_700_000_000 + i - 1000}))
    changes = e._store.connection.total_changes
    def load(**kw):
        return json.loads(tools.lcm_load_session({'session_id': 'window', **kw}, engine=e))
    def row_ids(result):
        return [r['store_id'] for r in result['messages']]
    page = load(anchor_store_id=ids[50])
    assert row_ids(page) == ids[44:63]
    assert page['has_more'] and page['next_cursor'] == ids[62]
    assert row_ids(load(after_store_id=page['next_cursor'])) == ids[63:]
    assert row_ids(load(anchor_store_id=ids[50], before=99, after=99)) == ids[10:91]
    assert row_ids(load(anchor_store_id=ids[50], before=-1, after=0)) == ids[50:51]
    assert row_ids(load(anchor_store_id=ids[50], before=2, after=2,
                        roles=['user'], time_from=1_700_000_000 + 50 - 1000,
                        time_to=1_700_000_000 + 51 - 1000)) == ids[50:52]
    assert row_ids(load(anchor_store_id=ids[50], before=2, after=2, limit=2)) == ids[48:50]
    for bad in (1, 99999, True, 'bad', None):
        rejected = load(anchor_store_id=bad)
        assert 'anchor_store_id' in rejected['error'] and 'messages' not in rejected
    for key in ('before', 'after'):
        assert 'error' in load(anchor_store_id=ids[50], **{key: None})
    assert [r['store_id'] for r in e._store.load_session_window(
        'window', anchor_store_id=ids[50], before=99, after=99)] == ids[38:63]
    assert e._store.connection.total_changes == changes


@pytest.mark.parametrize('filters', [
    {'roles': ['assistant']}, {'roles': ['tool']},
    {'time_from': 12, 'time_to': 14},
    {'roles': ['user'], 'time_from': 12, 'time_to': 14},
])
def test_anchor_filters_match_session_page(orchard, monkeypatch, filters):
    e = orchard
    for i in range(10, 17):
        monkeypatch.setattr(tools.time, 'time', lambda i=i: float(i))
        e._store.append('filtered', {'role': 'user' if i % 2 else 'assistant',
                                   'content': f'row {i}', 'timestamp': i + 1000})
    rows = e._store.load_session_page('filtered')
    changes = e._store.connection.total_changes
    actual = json.loads(tools.lcm_load_session(
        {'session_id': 'filtered', 'anchor_store_id': rows[3]['store_id'],
         'before': 3, 'after': 3, **filters}, engine=e))
    expected = e._store.load_session_page('filtered', **filters)
    assert [r['store_id'] for r in actual['messages']] == [r['store_id'] for r in expected]
    assert e._store.connection.total_changes == changes


def test_terminal_anchor_has_no_cursor(orchard):
    result = json.loads(tools.lcm_load_session(
        {'session_id': 'a', 'anchor_store_id': 1}, engine=orchard))
    assert result['messages'] and result['has_more'] is False
    assert result['next_cursor'] is None


@pytest.mark.parametrize('mode', ['roles', 'time', 'after', 'filtered_tail', 'limit'])
def test_anchor_continuation_keeps_scanned_boundary(orchard, monkeypatch, mode):
    e = orchard
    ids = []
    for i, role in enumerate(['user', 'assistant', 'assistant', 'user']):
        monkeypatch.setattr(tools.time, 'time', lambda i=i: float(i))
        ids.append(e._store.append('boundary', {'role': role, 'content': f'row {i}'}))
    args = {'session_id': 'boundary', 'anchor_store_id': ids[1], 'before': 0, 'after': 1}
    args.update({'roles': ['user']} if mode == 'roles' else
                {'time_from': 3} if mode == 'time' else
                {'after_store_id': ids[3]} if mode == 'after' else
                {'before': 1, 'roles': ['user']} if mode == 'filtered_tail' else
                {'before': 1, 'limit': 1})
    reads = []
    original = e._store.load_session_page
    def read(*a, **kw):
        reads.append(kw)
        return original(*a, **kw)
    monkeypatch.setattr(e._store, 'load_session_page', read)
    changes = e._store.connection.total_changes
    result = json.loads(tools.lcm_load_session(args, engine=e))
    expected = ids[:1] if mode in ('filtered_tail', 'limit') else []
    assert [r['store_id'] for r in result['messages']] == expected
    if mode == 'after':
        # A cursor past the window never moves backward: nothing follows the caller's own cursor.
        assert result['has_more'] is False and result['next_cursor'] is None
        assert e._store.connection.total_changes == changes
        return
    boundary = ids[0] if mode == 'limit' else ids[2]
    assert result['has_more'] is True and result['next_cursor'] == boundary
    assert reads[-1] == dict(after_store_id=boundary, limit=1, roles=args.get('roles'),
                            time_from=args.get('time_from'), time_to=None)
    follow = json.loads(tools.lcm_load_session(
        {'session_id': 'boundary', 'after_store_id': boundary,
         **{k: args[k] for k in ('roles', 'time_from') if k in args}}, engine=e))
    assert [r['store_id'] for r in follow['messages']] == (ids[1:] if mode == 'limit' else ids[3:])
    terminal = json.loads(tools.lcm_load_session({**args, 'time_to': 2}, engine=e)) if mode != 'time' else None
    if terminal is not None and mode != 'limit':
        assert terminal['has_more'] is False and terminal['next_cursor'] is None
    assert e._store.connection.total_changes == changes


@pytest.mark.parametrize('strict', [False, True])
def test_delta_seen_tail_keeps_novel_reference(orchard, strict):
    e = orchard
    e._config.recall_reference_strict = strict
    args = {'query': 'orchard', 'detail': 'answer_ready', 'limit': 3, 'seen_refs': []}
    initial = json.loads(tools.lcm_recall(args, engine=e))
    # Keep only the first-ranked ref novel; every unshipped tail ref is seen.
    seen = [h['exact_ref'] for h in initial['hits'][1:]]
    result = json.loads(tools.lcm_recall({**args, 'limit': 1, 'seen_refs': seen}, engine=e))
    assert result['delta']['novel_ref_count'] == 1


def test_strict_delta_session_cap_reports_continuation(orchard):
    e = orchard
    e._config.recall_reference_strict = True
    ids = [e._store.append('cap', {'role': 'user', 'content': f'needle row {i}'})
           for i in range(7)]
    changes = e._store.connection.total_changes
    args = {'query': 'needle', 'detail': 'answer_ready', 'seen_refs': [], 'limit': 10}
    first = json.loads(tools.lcm_recall(args, engine=e))
    assert len(first['hits']) == 5
    second = json.loads(tools.lcm_recall({**args, 'seen_refs': first['delta']['novel_refs']}, engine=e))
    assert len(second['hits']) == 2
    assert {h['store_id'] for h in first['hits'] + second['hits']} == set(ids)
    assert e._store.connection.total_changes == changes


def test_strict_delta_post_budget_rejection_reports_continuation(orchard, monkeypatch):
    e = orchard
    e._config.recall_reference_strict = True
    ids = [e._store.append(f'deferred-{i}', {'role': 'user', 'content': f'needle row {i}'})
           for i in range(26)]
    original = tools._lcm_recall_fts_arm
    def ranked(*a, **kw):
        hits, error = original(*a, **kw)
        hits.sort(key=lambda h: h['store_id'])
        # The stored row is valid, but this carried excerpt cannot be verified
        # once the selector has spent all 25 hydration slots.
        hits[-1].update(snippet='absent excerpt', _fts_snippet='absent excerpt')
        return hits, error
    monkeypatch.setattr(tools, '_lcm_recall_fts_arm', ranked)
    changes = e._store.connection.total_changes
    args = {'query': 'needle', 'detail': 'answer_ready', 'seen_refs': [], 'limit': 25}
    first = json.loads(tools.lcm_recall(args, engine=e))
    assert [h['store_id'] for h in first['hits']] == ids[:25]
    second = json.loads(tools.lcm_recall({**args, 'seen_refs': first['delta']['novel_refs']}, engine=e))
    assert [h['store_id'] for h in second['hits']] == ids[25:]
    assert e._store.connection.total_changes == changes


def test_strict_delta_refill_keeps_session_blocked_tail(orchard, monkeypatch):
    e = orchard
    e._config.recall_reference_strict = True
    ids = [e._store.append(sid, {'role': 'user', 'content': f'needle row {i}'})
           for i, sid in enumerate(['A'] * 5 + ['B', 'A'])]
    original = tools._lcm_recall_fts_arm
    def ranked(*a, **kw):
        hits, error = original(*a, **kw)
        return sorted(hits, key=lambda h: h['store_id']), error
    monkeypatch.setattr(tools, '_lcm_recall_fts_arm', ranked)
    args = {'query': 'needle', 'detail': 'answer_ready', 'limit': 5,
            'seen_refs': [f'lcm:{ids[5]}:0-12']}
    first = json.loads(tools.lcm_recall(args, engine=e))
    assert [h['store_id'] for h in first['hits']] == ids[:5]
    second = json.loads(tools.lcm_recall(
        {**args, 'seen_refs': args['seen_refs'] + first['delta']['novel_refs']}, engine=e))
    assert [h['store_id'] for h in second['hits']] == ids[6:]


@pytest.fixture
def internal_recall(recall_engine, monkeypatch):
    import importlib.util
    from pathlib import Path
    from hermes_lcm.engine import LCMEngine
    e = recall_engine
    e._config.embeddings_enabled = False
    for text in ("needle", "unrelated neighbor must not enter internal evidence"):
        e._store.append("one", {"role": "user", "content": text})
    monkeypatch.setattr(tools.time, "time", lambda: 1700000000)
    monkeypatch.setattr(e, "_disabled_tool_names", lambda: set(), raising=False)
    monkeypatch.setattr(e, "handle_tool_call", lambda *a, **kw:
        LCMEngine.handle_tool_call(e, *a, **kw), raising=False)
    spec = importlib.util.spec_from_file_location(
        "hermes_lcm.fix4_plugin", Path(__file__).parents[1] / "__init__.py")
    plugin = importlib.util.module_from_spec(spec)
    plugin.__package__ = "hermes_lcm"
    spec.loader.exec_module(plugin)
    return e, plugin


@pytest.mark.parametrize("consumer", ["pack", "proposal", "auto", "requirements"])
def test_internal_evidence_reads_ranked_recall(internal_recall, monkeypatch, consumer):
    from types import SimpleNamespace
    from hermes_lcm import answer_contract, evidence_compiler, evidence_pack
    e, plugin = internal_recall
    args = {"query": "needle", "detail": "answer_ready"}
    # Exercise every product-owned retrieval callback with real ranked recall.
    def consume(*a, retrieve, **kw):
        return {"context": retrieve(args)}
    monkeypatch.setattr(evidence_pack, "build_evidence_pack", consume)
    monkeypatch.setattr(evidence_compiler, "compile_evidence", consume)
    monkeypatch.setattr(evidence_compiler, "compile_preanswer_evidence", consume)
    monkeypatch.setattr(answer_contract, "compile_answer_contract",
                        lambda *a: SimpleNamespace(status="planned"))
    e._config.preanswer_evidence_enabled = True
    e._config.preanswer_evidence_mode = "requirements_v1"
    def invoke():
        if consumer == "requirements":
            return plugin._pre_llm_context(e, {"user_message": "needle", "baseline_refs": []})
        if consumer == "pack":
            return tools.lcm_evidence_pack({}, engine=e)
        return json.loads(tools.lcm_compile_evidence(
            {"question": "needle", "mode": consumer}, engine=e))
    assert len(json.loads(invoke()["context"])["hits"]) == 1
