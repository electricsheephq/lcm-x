"""#1188 unit 2: opt-in session breadth changes only the read-side order."""
import json

import pytest

from hermes_lcm import recall_delivery, tools
from tests import test_recall_session_anchor, test_lcm_recall

recall_engine = test_lcm_recall.recall_engine
orchard = test_recall_session_anchor.orchard


def test_default_bytes(orchard):
    golden = json.loads(test_recall_session_anchor.GOLDEN.read_text())
    assert test_recall_session_anchor.outputs(orchard) == golden['outputs']
    for detail in ('snippets', 'answer_ready'):
        assert tools.lcm_recall({'query': 'orchard', 'detail': detail}, engine=orchard,
                                min_sessions=0) == golden['outputs'][detail]


def entries(sessions):
    return [dict(hit=dict(session_id=s, store_id=i), score=1 / (i + 1))
            for i, s in enumerate(sessions)]


@pytest.mark.parametrize('sessions,limit,requested,anchor,expected,promoted,achieved', [
    (['A', 'A', 'A', 'B', 'C'], 3, 3, 1, [0, 1, 3, 2, 4], 1, 2),
    (['A', 'A', 'B'], 2, 2, 1, [0, 1, 2], 0, 1),
    (['A', None, 'B'], 2, 10, 0, [0, 2, 1], 1, 2),
    (['A', 'B', 'C'], 1, 10, 0, [0, 1, 2], 0, 1),
    (['A', 'A'], 2, 10, 0, [0, 1], 0, 1),
    ([], 2, 2, None, [], 0, 0),
])
def test_floor_preserves_entries_scores_and_anchor(sessions, limit, requested, anchor, expected, promoted, achieved):
    ordered = entries(sessions)
    before = json.dumps(ordered)
    protected = ordered[anchor] if anchor is not None else None
    result, info = tools._lcm_recall_session_floor(
        ordered, limit, requested, protected_entry=protected)
    assert [e['hit']['store_id'] for e in result] == expected
    assert sorted(map(id, result)) == sorted(map(id, ordered))
    assert json.dumps(ordered) == before
    if protected is not None:
        assert any(e is protected for e in result[:limit])
    assert info == dict(requested=requested, achieved=achieved,
                        promoted=promoted, delivered=None)


@pytest.fixture
def ranked(recall_engine, monkeypatch):
    e = recall_engine
    e._config.embeddings_enabled = False
    e._config.recall_reference_strict = False
    monkeypatch.setattr(tools.time, 'time', lambda: 1700000200)
    ids = [e._store.append(s, {'role': 'user', 'content': f'needle My favorite hobby is pottery. row {i}',
                              'timestamp': 1700000000}) for i, s in enumerate(('A', 'A', 'A', 'B', 'C'))]
    original = tools._lcm_recall_fts_arm
    calls = []
    def arm(*a, **kw):
        calls.append(kw['candidate_limit'])
        hits, error = original(*a, **kw)
        return sorted(hits, key=lambda h: h['store_id']), error
    monkeypatch.setattr(tools, '_lcm_recall_fts_arm', arm)
    return e, ids, calls


@pytest.mark.parametrize('guidance', ['v1', 'v2'])
@pytest.mark.parametrize('arg,requested', [({}, 0), ({'min_sessions': 2}, 2), ({'min_sessions': 3}, 3),
    ({'min_sessions': None}, 0), ({'min_sessions': 'junk'}, 0),
    ({'min_sessions': 99}, 10), ({'min_sessions': -4}, 0), ({'min_sessions': 0}, 0)])
def test_argument_pool_and_read_only(ranked, guidance, arg, requested):
    e, ids, calls = ranked
    e._config.recall_guidance = guidance
    changes = e._store.connection.total_changes
    result = json.loads(tools.lcm_recall({'query': 'needle', 'limit': 3, **arg}, engine=e))
    assert calls == [100 if requested else 50]
    if requested:
        assert result['provenance']['session_floor'] == dict(
            requested=requested, achieved=min(requested, 3), promoted=min(requested, 3) - 1,
            delivered=min(requested, 3))
        assert [h['store_id'] for h in result['hits']] == ([ids[0], ids[1], ids[3]] if requested == 2 else [ids[0], ids[3], ids[4]])
    else:
        assert 'session_floor' not in result['provenance']
        assert [h['store_id'] for h in result['hits']] == ids[:3]
    assert e._store.connection.total_changes == changes


@pytest.mark.parametrize('guidance', ['v1', 'v2'])
def test_delivery_count_after_fitting(ranked, monkeypatch, guidance):
    e, _, _ = ranked
    e._config.recall_guidance = guidance
    args = {'query': 'needle', 'detail': 'answer_ready', 'limit': 3, 'min_sessions': 3}
    full = json.loads(tools.lcm_recall(args, engine=e))
    assert full['provenance']['session_floor']['delivered'] == 3
    cap = len(json.dumps(full, ensure_ascii=False)) - len(json.dumps(full['hits'][-1], ensure_ascii=False)) + 40
    monkeypatch.setattr(tools, '_LCM_RECALL_RESPONSE_CHAR_CAP', cap)
    fitted = json.loads(tools.lcm_recall(args, engine=e))
    assert len(fitted['hits']) == 2
    assert fitted['provenance']['session_floor'] == dict(requested=3, achieved=3, promoted=2, delivered=2)


def test_session_delivery_refreshes_floor(ranked):
    e, _, _ = ranked
    result = json.loads(tools.lcm_recall({'query': 'needle', 'limit': 3, 'min_sessions': 3}, engine=e,
                                       delivery_unit='session'))
    sessions = {h['session_id'] for h in result['hits']}
    assert result['provenance']['session_floor']['delivered'] == len(sessions) == 3


def test_floor_never_replaces_first_occurrence_when_repeat_is_protected():
    ordered = entries(['A', 'B', 'A', 'C', 'D'])
    result, info = tools._lcm_recall_session_floor(
        ordered, 3, 3, protected_entry=ordered[2])
    assert result[0] is ordered[0]
    assert result == ordered
    assert info == dict(requested=3, achieved=2, promoted=0, delivered=None)


@pytest.mark.parametrize('value', [True, False, float('inf'), float('-inf'), 2.5])
@pytest.mark.parametrize('via_keyword', [False, True])
def test_an_invalid_argument_counts_as_none(ranked, value, via_keyword):
    e, _, _ = ranked
    # JSON's 1e999 is a real route to a non-finite Python float.
    if value == float('inf'):
        value = json.loads('1e999')
    args = {'query': 'needle', 'limit': 3}
    kwargs = {'min_sessions': value} if via_keyword else {}
    if not via_keyword:
        args['min_sessions'] = value
    changes = e._store.connection.total_changes
    result = json.loads(tools.lcm_recall(args, engine=e, **kwargs))
    assert result['hits'] and 'session_floor' not in result['provenance']
    assert e._store.connection.total_changes == changes


@pytest.mark.parametrize('delivery_unit', ['hits', 'session'])
def test_real_anchor_receipt_after_floor(recall_engine, monkeypatch, delivery_unit):
    from hermes_lcm import tokens

    e = recall_engine
    e._config.recall_reference_strict = False
    monkeypatch.setattr(tools, 'resolve_provider', lambda config: test_lcm_recall.MockProvider())
    monkeypatch.setattr(tools.time, 'time', lambda: 1700000200)
    monkeypatch.setattr(tokens, '_get_encoder', lambda: None)
    sessions = ['A', 'A', 'A', 'A', 'B', 'C', 'A', 'D']
    ids = []
    for i, session in enumerate(sessions, 1):
        text = f'needle distinct row {i} ' + 'x' * (58000 if i == 7 else 5000 if session != 'A' else 0)
        ids.append(e._store.append(session, {'role': 'user', 'content': text, 'timestamp': 1700000000}))
    assert ids == list(range(1, 9))
    original_fts = tools._lcm_recall_fts_arm
    summary_hits = []

    def fts(*args, **kwargs):
        hits, error = original_fts(*args, **kwargs)
        summary_hits[:] = hits
        return sorted(hits, key=lambda h: (h['store_id'] != 7, h['store_id'])), error

    monkeypatch.setattr(tools, '_lcm_recall_fts_arm', fts)
    monkeypatch.setattr(tools, '_lcm_recall_summary_arm',
                        lambda *args, **kwargs: (list(summary_hits), 'full', 8, 8, [], None))
    original_fuse = tools.fuse_candidates

    def fuse(arms, weights):
        assert arms['fts'][0]['store_id'] == 7
        assert arms['summary']
        ordered, names, weights = original_fuse(arms, weights)
        return sorted(ordered, key=lambda entry: entry['hit']['store_id']), names, weights

    monkeypatch.setattr(tools, 'fuse_candidates', fuse)
    # Keep the real anchor, floor and both delivery implementations.
    captured = []
    original_delivery = recall_delivery.deliver_recall

    def deliver(ordered, **kwargs):
        captured.extend(ordered)
        return original_delivery(ordered, **kwargs)

    monkeypatch.setattr(recall_delivery, 'deliver_recall', deliver)
    changes = e._store.connection.total_changes
    result = json.loads(tools.lcm_recall(
        {'query': 'needle', 'limit': 4, 'min_sessions': 4}, engine=e, delivery_unit=delivery_unit))
    assert result['provenance']['arms_run'] == ['fts', 'summary']
    assert 7 in [hit['store_id'] for hit in result['hits']]
    assert result['provenance']['fts_anchor']['delivered'] is True
    position = next(i for i, entry in enumerate(captured, 1) if entry['hit']['store_id'] == 7)
    assert result['provenance']['fts_anchor']['position'] == position
    assert result['provenance']['fts_anchor']['fired'] is True
    assert sorted(entry['hit']['store_id'] for entry in captured) == ids
    assert e._store.connection.total_changes == changes
