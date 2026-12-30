"""The retired breadth argument does not change recall or its FTS anchor."""
import json

import pytest

from hermes_lcm import recall_delivery, tools
from tests import test_recall_session_anchor, test_lcm_recall

recall_engine = test_lcm_recall.recall_engine
orchard = test_recall_session_anchor.orchard


def test_default_bytes(orchard):
    golden = json.loads(test_recall_session_anchor.GOLDEN.read_text())
    assert test_recall_session_anchor.outputs(orchard) == golden['outputs']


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


@pytest.mark.parametrize('value', [3, None, 'junk', True, float('inf')])
def test_retired_argument_does_not_change_the_pool(ranked, value):
    engine, ids, calls = ranked
    changes = engine._store.connection.total_changes
    args = {'query': 'needle', 'limit': 3}
    baseline = tools.lcm_recall(args, engine=engine)
    assert tools.lcm_recall({**args, 'min_sessions': value}, engine=engine) == baseline
    assert calls == [50, 50]
    assert [hit['store_id'] for hit in json.loads(baseline)['hits']] == ids[:3]
    assert engine._store.connection.total_changes == changes


@pytest.mark.parametrize('inside', [False, True])
def test_real_anchor_receipt(recall_engine, monkeypatch, inside):
    """``inside``: the best word hit is on the page already and must not make room for another chat."""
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
        if inside:  # the scores decide the order again after the fusion: 1, 2, 3, 7, then the other chats
            for entry in ordered:
                entry['rrf_score'] = 1 / (3.5 if entry['hit']['store_id'] == 7 else entry['hit']['store_id'])
        return sorted(ordered, key=lambda entry: entry['hit']['store_id']), names, weights

    monkeypatch.setattr(tools, 'fuse_candidates', fuse)
    # Keep the real anchor and delivery.
    captured = []
    original_delivery = recall_delivery.deliver_recall

    def deliver(ordered, **kwargs):
        captured.extend(ordered)
        return original_delivery(ordered, **kwargs)

    monkeypatch.setattr(recall_delivery, 'deliver_recall', deliver)
    changes = e._store.connection.total_changes
    result = json.loads(tools.lcm_recall(
        {'query': 'needle', 'limit': 4, 'min_sessions': 4}, engine=e))
    assert result['provenance']['arms_run'] == ['fts', 'summary']
    assert 7 in [hit['store_id'] for hit in result['hits']]
    assert sorted(entry['hit']['store_id'] for entry in captured) == ids
    assert e._store.connection.total_changes == changes
    assert result['provenance']['fts_anchor']['fired'] is not inside
    if inside:
        return
    assert result['provenance']['fts_anchor']['delivered'] is True
    position = next(i for i, entry in enumerate(captured, 1) if entry['hit']['store_id'] == 7)
    assert result['provenance']['fts_anchor']['position'] == position
