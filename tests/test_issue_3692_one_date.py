"""One caller calendar for every store searched by the cloud merger (#3692)."""

import json
import math
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timedelta

import pytest

if sys.platform == "win32":  # The cloud reader is POSIX-only (#3178); a stand-in fcntl can hide that here.
    pytest.skip("the cloud reader needs POSIX", allow_module_level=True)

from hermes_lcm import cloud_reader as cr
from hermes_lcm import mcp_reader
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG
from tests import test_cloud_reader as cloud
from tests.test_cloud_reader import clients as clients
from tests.test_claude_code_store import _entry, _transcript


TOOLS = ('lcm_grep', 'lcm_recall')
BANGKOK = 'Asia/Bangkok'
NEW_YORK = 'America/New_York'
DAY = '2026-11-25'
START = '2026-11-24T17:00:00+00:00'
END = '2026-11-25T17:00:00+00:00'
PREFIXES = [copy.replace('-', '') for copy in cloud.COPIES[:2]]
OWN = cloud.OWN.replace('-', '')
REFUSAL = 'time_from ISO timestamp must include a timezone offset or Z'


def store(base, name, start, end):
    home = base / name
    config = LCMConfig(database_path=str(home / 'lcm.db'), embeddings_enabled=False)
    db = cloud.cc.admit(home, hermes_home=base / 'unused-hermes')
    writer = cloud.cc.open_store(db, home, config)
    first, following = datetime.fromisoformat(start), datetime.fromisoformat(end)
    stamps = [first - timedelta(seconds=1), first, following - timedelta(seconds=1), following]
    entries = [_entry('user', f'u{i}', f'{name} marker boundary {i}', name, timestamp=stamp.isoformat())
               for i, stamp in enumerate(stamps, 1)]
    transcript = _transcript(home / 'fixture', entries, name)
    assert cloud.cc.drain(writer, cloud.cc.Lineage(name, None, transcript)) == 'drained'
    SummaryDAG(db).close()
    assert cloud.cc.to_rollback_journal(writer.connection)
    writer.close()
    assert cloud.cc.leave_readable(db)
    assert db.stat().st_size < 5_000_000
    return home


def profile(home, enabled, zone, extra=''):
    (home / '.env').write_text(f'LCM_EMBEDDINGS_ENABLED=false\n'
                               f'LCM_LOCAL_DAYS={str(enabled).lower()}\nLCM_SUMMARY_TIME_ZONE={zone}\n{extra}')


def corpus(base, start, end, zone, enabled=True):
    local = store(base, 'local', start, end)
    profile(local, enabled, zone)
    cloud.optin(local)
    for i, (other_enabled, other_zone) in enumerate(((False, 'UTC'), (True, NEW_YORK))):
        source = store(base, f'remote{i}', start, end)
        generation = cloud.copy_generation(source, local, cloud.COPIES[i])
        profile(cloud.view_folder(generation), other_enabled, other_zone)
    return local


def hit_ids(body, tool):
    return {hit['store_id'] for hit in body['results' if tool == 'lcm_grep' else 'hits']}


def assert_window(body, tool, start, end, zone=None):
    window = body if tool == 'lcm_grep' else body['time_window']
    assert (window['time_from'], window['time_to']) == (start, end)
    assert body.get('time_zone') == zone


def assert_search(client, tool, bounds, start, end, zone=None):
    body = client.body(tool, query='marker', limit=10, **bounds)
    assert 'error' not in body, body
    assert hit_ids(body, tool) == {2, 3}
    assert_window(body, tool, start, end, zone)
    assert len(body['other_stores']) == 2
    for entry, prefix in zip(body['other_stores'], PREFIXES):
        assert entry['copy_id'] == prefix and entry['status'] == 'ok', entry
        assert {hit['store_id'] for hit in entry['hits']} == {f'{prefix}:2', f'{prefix}:3'}
    # Route each query using a qualified session id (also works for the local store).
    for prefix, session in zip([OWN, *PREFIXES], ['local', 'remote0', 'remote1']):
        routed = client.body(tool, query='marker', limit=10, session_id=f'{prefix}:{session}', **bounds)
        assert 'error' not in routed, routed
        expected = {2, 3} if prefix == OWN else {f'{prefix}:2', f'{prefix}:3'}
        assert hit_ids(routed, tool) == expected
        assert_window(routed, tool, start, end, zone)


@pytest.mark.parametrize(('zone', 'day', 'start', 'end'), [
    (BANGKOK, DAY, START, END),
    (NEW_YORK, '2026-11-01', '2026-11-01T04:00:00+00:00', '2026-11-02T05:00:00+00:00'),
])
@pytest.mark.parametrize('tool', TOOLS)
def test_caller_day(tmp_path, clients, zone, day, start, end, tool):
    local = corpus(tmp_path, start, end, zone)
    client = clients(tmp_path, local)
    cloud.ready(client, 2)
    lower = datetime.fromisoformat(start).timestamp()
    upper = datetime.fromisoformat(end).timestamp()
    # Explicit offset timestamps select the same rows on the base, even at DST.
    assert_search(client, tool, {'time_from': start, 'time_to':
                  (datetime.fromisoformat(end) - timedelta(seconds=1)).isoformat()}, lower, upper - 1)
    assert_search(client, tool, {'time_from': day, 'time_to': day}, lower,
                  math.nextafter(upper, -math.inf), zone)
    assert not (client.log / 'connections').exists()


@pytest.mark.parametrize('tool', TOOLS)
def test_caller_off(tmp_path, clients, tool):
    local = corpus(tmp_path, START, END, BANGKOK, enabled=False)
    client = clients(tmp_path, local)
    cloud.ready(client, 2)
    args = {'query': 'marker', 'time_from': DAY, 'time_to': DAY}
    body = client.body(tool, **args)
    assert body['error'] == REFUSAL
    assert all(entry['status'] == 'unavailable' and not entry['hits'] for entry in body['other_stores'])
    for prefix, session in zip([OWN, *PREFIXES], ['local', 'remote0', 'remote1']):
        assert client.body(tool, session_id=f'{prefix}:{session}', **args)['error'] == REFUSAL
    assert not (client.log / 'connections').exists()


def test_only_day_settings_and_local_argv(tmp_path, clients, monkeypatch):
    # Observe the actual child launch argv and the config/environment it serves.
    local = corpus(tmp_path, START, END, BANGKOK)
    inherited = tmp_path / 'inherited-calendar'
    monkeypatch.setenv('LCMX_DAYS_FROM', str(inherited))
    wrapper = cloud.WRAPPER.replace(
        "pid = os.getpid()",
        f"""pid = os.getpid()
expected = {str(local)!r} if home.name.startswith('view-') else None
received_calendar = os.environ.get('LCMX_DAYS_FROM') == expected""",
    ).replace(
        "def traced(reader, request): record(request); return handle(reader, request)",
        """def traced(reader, request):
        state = {'argv': sys.argv[1:], 'enabled': reader.config.local_days,
                 'zone': reader.config.summary_time_zone, 'floor': reader.config.recall_min_sessions,
                 'other_env': os.environ.get('LCM_RECALL_MIN_SESSIONS'),
                 'provider_present': 'FAKE_PROVIDER_KEY' in os.environ,
                 'received_calendar': received_calendar, 'calendar_present': 'LCMX_DAYS_FROM' in os.environ}
        (log / (str(pid) + '.state')).write_text(json.dumps(state))
        record(request)
        return handle(reader, request)""",
    )
    monkeypatch.setattr(cloud, 'WRAPPER', wrapper)
    profile(local, True, BANGKOK, 'LCM_RECALL_MIN_SESSIONS=7\nFAKE_PROVIDER_KEY=planted-fake-provider\n')
    client = clients(tmp_path, local)
    merged = json.dumps(cloud.ready(client, 2))
    assert str(inherited) not in merged and str(local) not in merged
    local_argv = ['--store', str(local / 'lcm.db'), '--hermes-home', str(local), '--log-dir', str(client.log)]
    state = json.loads((client.log / f'{client.pids(False)[0]}.state').read_text())
    assert state['argv'] == local_argv
    assert state['floor'] == 7 and state['other_env'] == '7' and not state['provider_present']
    assert state['enabled'] is True and state['zone'] == BANGKOK
    assert state['received_calendar'] and not state['calendar_present']
    for pid in client.pids(True):
        state = json.loads((client.log / f'{pid}.state').read_text())
        assert state['enabled'] is True and state['zone'] == BANGKOK
        assert state['floor'] == LCMConfig().recall_min_sessions
        assert state['other_env'] is None and not state['provider_present']
        assert state['received_calendar'] and not state['calendar_present']
        assert len(state['argv']) == len(local_argv)
        log_text = (client.log / f'lcm-x-mcp-{pid}.log').read_text()
        assert 'planted-fake-provider' not in log_text and 'LCM_RECALL_MIN_SESSIONS' not in log_text
    for pid in client.pids():
        for path in (client.log / f'lcm-x-mcp-{pid}.log', client.log / f'{pid}.replies'):
            output = path.read_text()
            assert str(inherited) not in output and str(local) not in output
    assert not (client.log / 'connections').exists()


def test_released_reader_argv(tmp_path, clients, monkeypatch):
    # A released replica reader accepts only these flags and ignores the new environment variable.
    wrapper = cloud.WRAPPER.replace(
        "log = pathlib.Path(sys.argv[sys.argv.index('--log-dir') + 1])",
        """if pathlib.Path(sys.argv[sys.argv.index('--hermes-home') + 1]).name.startswith('view-'):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--store', required=True)
    parser.add_argument('--hermes-home', required=True)
    parser.add_argument('--log-dir', default='')
    parser.parse_args()
    os.environ.pop('LCMX_DAYS_FROM', None)
log = pathlib.Path(sys.argv[sys.argv.index('--log-dir') + 1])""",
    )
    monkeypatch.setattr(cloud, 'WRAPPER', wrapper)
    local = corpus(tmp_path, START, END, BANGKOK)
    client = clients(tmp_path, local)
    cloud.ready(client, 2)
    for tool in TOOLS:
        body = client.body(tool, query='marker', limit=10)
        assert hit_ids(body, tool) == {1, 2, 3, 4}
        assert len(body['other_stores']) == 2
        for entry, prefix in zip(body['other_stores'], PREFIXES):
            assert entry['copy_id'] == prefix and entry['status'] == 'ok', entry
            assert {hit['store_id'] for hit in entry['hits']} == {f'{prefix}:{i}' for i in range(1, 5)}
        assert_search(client, tool, {'time_from': START, 'time_to':
                      (datetime.fromisoformat(END) - timedelta(seconds=1)).isoformat()},
                      datetime.fromisoformat(START).timestamp(), datetime.fromisoformat(END).timestamp() - 1)
    assert not (client.log / 'connections').exists()


def test_missing_home_and_repeated_reader_args(tmp_path, clients, monkeypatch):
    local = tmp_path / 'caller'
    remote = store(tmp_path, 'remote', START, END)
    profile(remote, True, NEW_YORK, 'LCM_RECALL_MIN_SESSIONS=3\n')
    argv = ['reader', '--store', str(local / 'lcm.db'), '--hermes-home', str(local)]
    once = cr.reader_args(argv, remote)
    twice = cr.reader_args(once, tmp_path / 'next')
    assert argv == ['reader', '--store', str(local / 'lcm.db'), '--hermes-home', str(local)]
    assert once == ['reader', '--store', str(remote / 'lcm.db'), '--hermes-home', str(remote)]
    assert twice == ['reader', '--store', str(tmp_path / 'next' / 'lcm.db'), '--hermes-home', str(tmp_path / 'next')]
    env = {}
    mcp_reader.apply_profile_environment(remote, env, days_from=local)
    assert 'LCM_LOCAL_DAYS' not in env and 'LCM_SUMMARY_TIME_ZONE' not in env
    assert env['LCM_RECALL_MIN_SESSIONS'] == '3' and env['HERMES_HOME'] == str(remote)
    monkeypatch.setenv('LCMX_DAYS_FROM', str(local))
    client = clients(tmp_path, remote, stock=True)
    for tool in TOOLS:
        assert client.body(tool, query='marker', time_from=DAY)['error'] == REFUSAL
        assert hit_ids(client.body(tool, query='marker'), tool) == {1, 2, 3, 4}
    assert not (client.log / 'connections').exists()


def test_empty_days_from(tmp_path, clients, monkeypatch):
    local = store(tmp_path, 'local', START, END)
    profile(local, True, BANGKOK)
    monkeypatch.setenv('LCMX_DAYS_FROM', '')
    client = clients(tmp_path, local, stock=True)
    for tool in TOOLS:
        body = client.body(tool, query='marker', time_from=DAY, time_to=DAY)
        assert hit_ids(body, tool) == {2, 3}
        assert body['time_zone'] == BANGKOK
    assert not (client.log / 'connections').exists()


def note(home, zone):
    """The store's own time zone (#3280), as the plugin notes it."""
    db = home / 'lcm.db'
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES ('local_day_zone', ?)", (zone,))


def own_corpus(base, zone, others=(NEW_YORK, 'UTC'), *, host_times=True):
    """Stores with a zone of their own and no setting; ``None`` is a store that keeps none.

    Without host times the times of the messages are those at which they were stored.
    """
    homes = [store(base, name, START, END) for name in ('local', 'remote0', 'remote1')]
    for home, own in zip(homes, (zone, *others)):
        (home / '.env').write_text('LCM_EMBEDDINGS_ENABLED=false\n')
        if own:
            note(home, own)
        if not host_times:
            with closing(sqlite3.connect(home / 'lcm.db')) as conn, conn:
                conn.execute('UPDATE messages SET timestamp = observed_at, observed_at = NULL')
    cloud.optin(homes[0])
    for i, home in enumerate(homes[1:]):
        (cloud.view_folder(cloud.copy_generation(home, homes[0], cloud.COPIES[i])) / '.env').write_text(
            'LCM_EMBEDDINGS_ENABLED=false\n')
    return homes[0]


@pytest.mark.parametrize('tool', TOOLS)
def test_the_callers_own_zone_counts_in_every_store(tmp_path, clients, tool):
    local = own_corpus(tmp_path, BANGKOK)
    client = clients(tmp_path, local)
    cloud.ready(client, 2)
    start, end = (datetime.fromisoformat(edge).timestamp() for edge in (START, END))
    assert_search(client, tool, {'time_from': DAY, 'time_to': DAY}, start, math.nextafter(end, -math.inf), BANGKOK)
    listed = json.dumps(client.request('tools/list'))
    assert f'that day in {BANGKOK}.' in listed and NEW_YORK not in listed
    # The store gets another zone while the readers run: the readers of the other stores start again with it.
    note(local, 'Asia/Tokyo')
    client.body(tool, query='marker')
    cloud.ready(client, 2)
    body = client.body(tool, query='marker', time_from=DAY, time_to=DAY)
    routed = client.body(tool, query='marker', session_id=f'{PREFIXES[0]}:remote0', time_from=DAY, time_to=DAY)
    assert body['time_zone'] == routed['time_zone'] == 'Asia/Tokyo'


def test_the_stored_day_of_a_hit_is_the_callers_day_in_every_store(tmp_path, clients):
    client = clients(tmp_path, own_corpus(tmp_path, BANGKOK, host_times=False))
    cloud.ready(client, 2)
    body = client.body('lcm_recall', query='marker', time_from=DAY, time_to=DAY)
    found = [body['hits'], *(entry['hits'] for entry in body['other_stores'])]
    assert [[hit['stored'] for hit in hits] for hits in found] == [[DAY, DAY]] * 3, body


@pytest.mark.parametrize('zone', [None, 'UTC'])
def test_a_caller_without_local_days_never_gets_another_stores_days(tmp_path, clients, zone):
    client = clients(tmp_path, own_corpus(tmp_path, zone))
    cloud.ready(client, 2)
    for tool in TOOLS:
        args = {'query': 'marker', 'time_from': DAY, 'time_to': DAY}
        body = client.body(tool, **args)
        assert body['error'] == REFUSAL and not any(entry['hits'] for entry in body['other_stores'])
        for prefix, session in zip(PREFIXES, ('remote0', 'remote1')):
            assert client.body(tool, session_id=f'{prefix}:{session}', **args)['error'] == REFUSAL


def test_the_callers_switch_wins_over_its_own_zone(tmp_path, clients):
    local = own_corpus(tmp_path, BANGKOK)
    profile(local, True, 'Asia/Tokyo')
    client = clients(tmp_path, local)
    cloud.ready(client, 2)
    for session in ('local', f'{PREFIXES[0]}:remote0'):
        body = client.body('lcm_grep', query='marker', session_id=session, time_from=DAY, time_to=DAY)
        assert body['time_zone'] == 'Asia/Tokyo'
