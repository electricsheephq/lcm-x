"""T1-24: pin every non-test callback occurrence, without a profiler."""
import ast
import os
from collections import Counter
from pathlib import Path

import pytest

from tests.message_store_callback_audit import METHODS, ROOT

# Each occurrence is pinned, including callback clearing and getattr strings.
ALLOWLIST = (
    ('bench/fmp/tests/test_switches.py', 'make_store.frozen_connect', 'create_function', 'instrument, not product: connection is the instrumented connection'),
    ('bench/instruments/busy_bar/holds.py', 'probe.traced_connect', 'set_trace_callback', 'instrument, not product: conn is the instrumented connection'),
    ('bench/instruments/gate_kit/live_rows/l1_planner.py', 'main.traced_connect', 'set_trace_callback', 'instrument, not product: conn is the instrumented connection; counts the L1 planner check statements executed'),
    ('bench/instruments/gate_kit/live_rows/run.py', 'trace_transactions.connect', 'set_trace_callback', 'instrument, not product: conn is the instrumented connection; the --trace-txn diagnostic'),
    ('bench/instruments/local_catchup/tests/test_1653.py', 'test_08_audit_reads_one_snapshot.concurrent', 'set_trace_callback', 'instrument, not product: c is the instrumented connection'),
    ('bench/instruments/local_catchup/tests/test_i2_fix1.py', 'test_cheap_counts_ignore_new_trace_and_foreign_identity.connect', 'set_trace_callback', 'instrument, not product: c is the instrumented connection'),
    ('bench/instruments/memory_experiment/clock.py', 'clocks.frozen_connect', 'create_function', "instrument, not product: connection is the instrumented connection; the database's date functions read T"),
    ('bench/instruments/reliability/test_reply_held_fault.py', 'test_kill_exit_checks_rollback_order', 'set_trace_callback', 'instrument, not product: held.reservation is the instrumented connection'),
    ('bench/instruments/store_hint_replay/hint.py', 'count_readings', 'set_progress_handler', 'instrument, not product: clears the deadline handler on the private replay connection'),
    ('bench/instruments/store_hint_replay/hint.py', 'count_readings', 'set_progress_handler', 'instrument, not product: enforces each reading deadline on the private replay connection'),
    ('bench/instruments/store_hint_replay/tests/test_store_hint_replay.py', 'test_note_exclusion_uses_rowid_lookup', 'set_trace_callback', 'instrument, not product: captures the generated fixture MATCH query for EXPLAIN QUERY PLAN'),
    ('bench/instruments/store_hint_replay/tests/test_store_hint_replay.py', 'test_note_exclusion_uses_rowid_lookup', 'set_trace_callback', 'instrument, not product: clears the query trace on the generated fixture connection'),
    ('bench/instruments/store_hint_replay/tests/test_store_hint_replay.py', 'test_one_query_per_candidate_matches_independent_readings', 'set_trace_callback', 'instrument, not product: counts MATCH queries on the generated fixture connection'),
    ('cloud_view.py', 'connect', 'create_function', "view builder's own private connection; lineage_hit reads no engine state"),
    ('cloud_view.py', 'connect', 'create_function', "view builder's own private connection; metadata_hit reads no engine state"),
    ('command.py', '_embedding_pending_rows', 'create_function', 'the connection _register_summary_has_text registers on (VectorStore.connection or _embedding_read_connection, each opened independently of MessageStore); a frozenset membership test for summaries deferred in this catch-up chain'),
    ('command.py', '_register_summary_has_text', 'create_function', 'VectorStore.connection or _embedding_read_connection; each opens a connection independently of MessageStore'),
    ('command_status.py', 'local_index_note', 'set_progress_handler', 'read-only conn from command._embedding_read_connection, given by both callers; separate from MessageStore._conn; a deadline for the two counts'),
    ('command_status.py', 'local_index_note', 'set_progress_handler', 'clears that deadline on the same read-only connection'),
    ('db_bootstrap.py', 'SharedConnection.set_trace_callback', 'set_trace_callback', 'sets none itself: hands on the callback of a caller without the prefix of the thread (#4141); the product has no such caller'),
    ('db_bootstrap.py', 'SharedConnection.set_trace_callback', 'set_trace_callback', 'clears the callback of such a caller'),
    ('db_bootstrap.py', '_read_ahead', 'set_progress_handler', 'own connection, opened and closed here; separate from MessageStore._conn; ends the reading on unload'),
    ('db_bootstrap.py', '_run_background_integrity_scan', 'set_progress_handler', 'own connection, opened and closed here; separate from MessageStore._conn; the check gives way to a write (#4119)'),
    ('docs/process/evidence/1880-persisted-hold/cost/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe under docs/process/evidence; sets a trace callback on the MessageStore connection by design, to measure its statements'),
    ('docs/process/evidence/1880-persisted-hold/cost/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe on held._dag._conn, the separate DAG connection'),
    ('docs/process/evidence/1880-persisted-hold/cost/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe on held._lifecycle._conn, the separate lifecycle connection'),
    ('docs/process/evidence/1880-persisted-hold/cost/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe under docs/process/evidence; sets a trace callback on the MessageStore connection by design, to measure its statements'),
    ('docs/process/evidence/1880-persisted-hold/cost/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe on held._dag._conn, the separate DAG connection'),
    ('docs/process/evidence/1880-persisted-hold/cost/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe on held._lifecycle._conn, the separate lifecycle connection'),
    ('docs/process/evidence/1880-persisted-hold/cost-final-hosted/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe under docs/process/evidence; sets a trace callback on the MessageStore connection by design, to measure its statements'),
    ('docs/process/evidence/1880-persisted-hold/cost-final-hosted/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe on held._dag._conn, the separate DAG connection'),
    ('docs/process/evidence/1880-persisted-hold/cost-final-hosted/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe on held._lifecycle._conn, the separate lifecycle connection'),
    ('docs/process/evidence/1880-persisted-hold/cost-final-hosted/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe under docs/process/evidence; sets a trace callback on the MessageStore connection by design, to measure its statements'),
    ('docs/process/evidence/1880-persisted-hold/cost-final-hosted/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe on held._dag._conn, the separate DAG connection'),
    ('docs/process/evidence/1880-persisted-hold/cost-final-hosted/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe on held._lifecycle._conn, the separate lifecycle connection'),
    ('docs/process/evidence/1880-persisted-hold/cost-h2/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe under docs/process/evidence; sets a trace callback on the MessageStore connection by design, to measure its statements'),
    ('docs/process/evidence/1880-persisted-hold/cost-h2/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe on held._dag._conn, the separate DAG connection'),
    ('docs/process/evidence/1880-persisted-hold/cost-h2/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe on held._lifecycle._conn, the separate lifecycle connection'),
    ('docs/process/evidence/1880-persisted-hold/cost-h2/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe under docs/process/evidence; sets a trace callback on the MessageStore connection by design, to measure its statements'),
    ('docs/process/evidence/1880-persisted-hold/cost-h2/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe on held._dag._conn, the separate DAG connection'),
    ('docs/process/evidence/1880-persisted-hold/cost-h2/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe on held._lifecycle._conn, the separate lifecycle connection'),
    ('docs/process/evidence/1880-persisted-hold/cost-h2-failed-hosted/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe under docs/process/evidence; sets a trace callback on the MessageStore connection by design, to measure its statements'),
    ('docs/process/evidence/1880-persisted-hold/cost-h2-failed-hosted/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe on held._dag._conn, the separate DAG connection'),
    ('docs/process/evidence/1880-persisted-hold/cost-h2-failed-hosted/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe on held._lifecycle._conn, the separate lifecycle connection'),
    ('docs/process/evidence/1880-persisted-hold/cost-h2-failed-hosted/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe under docs/process/evidence; sets a trace callback on the MessageStore connection by design, to measure its statements'),
    ('docs/process/evidence/1880-persisted-hold/cost-h2-failed-hosted/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe on held._dag._conn, the separate DAG connection'),
    ('docs/process/evidence/1880-persisted-hold/cost-h2-failed-hosted/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe on held._lifecycle._conn, the separate lifecycle connection'),
    ('docs/process/evidence/1880-persisted-hold/cost-integration-delta/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe under docs/process/evidence; sets a trace callback on the MessageStore connection by design, to measure its statements'),
    ('docs/process/evidence/1880-persisted-hold/cost-integration-delta/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe on held._dag._conn, the separate DAG connection'),
    ('docs/process/evidence/1880-persisted-hold/cost-integration-delta/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe on held._lifecycle._conn, the separate lifecycle connection'),
    ('docs/process/evidence/1880-persisted-hold/cost-integration-delta/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe under docs/process/evidence; sets a trace callback on the MessageStore connection by design, to measure its statements'),
    ('docs/process/evidence/1880-persisted-hold/cost-integration-delta/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe on held._dag._conn, the separate DAG connection'),
    ('docs/process/evidence/1880-persisted-hold/cost-integration-delta/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe on held._lifecycle._conn, the separate lifecycle connection'),
    ('docs/process/evidence/1880-persisted-hold/cost-review-delta/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe under docs/process/evidence; sets a trace callback on the MessageStore connection by design, to measure its statements'),
    ('docs/process/evidence/1880-persisted-hold/cost-review-delta/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe on held._dag._conn, the separate DAG connection'),
    ('docs/process/evidence/1880-persisted-hold/cost-review-delta/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe on held._lifecycle._conn, the separate lifecycle connection'),
    ('docs/process/evidence/1880-persisted-hold/cost-review-delta/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe under docs/process/evidence; sets a trace callback on the MessageStore connection by design, to measure its statements'),
    ('docs/process/evidence/1880-persisted-hold/cost-review-delta/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe on held._dag._conn, the separate DAG connection'),
    ('docs/process/evidence/1880-persisted-hold/cost-review-delta/cost_probe.py', 'main', 'set_trace_callback', 'instrument, not product: archived cost probe on held._lifecycle._conn, the separate lifecycle connection'),
    ('expand_tools.py', '_branch_origins', 'set_progress_handler', 'local conn from sqlite3.connect(mode=ro) in this function; separate from MessageStore._conn'),
    ('retrieval_core.py', '_run_pooled_knn', 'set_progress_handler', 'VectorStore/ReadOnlyVectorStore._conn; each constructor opens its own connection, separate from MessageStore'),
    ('retrieval_core.py', '_run_pooled_knn', 'set_progress_handler', 'VectorStore/ReadOnlyVectorStore._conn; each constructor opens its own connection, separate from MessageStore'),
    ('retrieval_core.py', 'hydrate_chunk_hits', 'set_progress_handler', 'local conn from sqlite3.connect(mode=ro) in this function; separate from MessageStore._conn'),
    ('retrieval_core.py', 'hydrate_semantic_nodes', 'set_progress_handler', 'local conn from sqlite3.connect(mode=ro) in this function; separate from MessageStore._conn'),
    ('retrieval_core.py', 'duplicate_identity_rows', 'set_progress_handler', 'local conn from sqlite3.connect(mode=ro) in this function; separate from MessageStore._conn'),
    ('tools.py', '_recall_index_reach', 'set_progress_handler', 'read-only conn from command._embedding_read_connection, opened and closed in this function; separate from MessageStore._conn'),
    ('tools.py', '_lcm_recall_event_time_rows', 'set_progress_handler', 'local conn from sqlite3.connect(mode=ro) in this function; separate from MessageStore._conn'),
    ('tools.py', '_lcm_recall_summary_event_time_rows', 'set_progress_handler', 'local conn from sqlite3.connect(mode=ro) in this function; separate from MessageStore._conn'),
    ('tools.py', '_lcm_recall_summary_source_hits', 'set_progress_handler', 'local conn from sqlite3.connect(mode=ro) in this function; separate from MessageStore._conn'),
    ('tools.py', '_lcm_recall_has_usable_vector_corpus', 'set_progress_handler', 'local conn from sqlite3.connect(mode=ro) in this function; separate from MessageStore._conn'),
    ('tools.py', '_lcm_status_embeddings', 'set_progress_handler', 'local read-only conn from command._embedding_read_connection; separate from MessageStore._conn'),
    ('tools.py', '_lcm_status_embeddings', 'set_progress_handler', 'clears that local read-only connection before reading the next profile'),
    ('unended_catchup.py', 'UnendedCatchupMixin._recover_cut_session', 'set_progress_handler',
     'deadline on a private read-only state.db connection closed before the MessageStore append'),
    ('vector_store.py', 'VectorStore._load_binary_with_deadline', 'set_progress_handler', 'VectorStore._conn; _init_db opens it independently of MessageStore'),
    ('vector_store.py', 'VectorStore._load_binary_with_deadline', 'set_progress_handler', 'VectorStore._conn; _init_db opens it independently of MessageStore'),
)


class _Sites(ast.NodeVisitor):
    def __init__(self, path, sites):
        self.path, self.sites, self.names = path, sites, []

    def scoped(self, node):
        self.names.append(node.name)
        self.generic_visit(node)
        self.names.pop()

    visit_ClassDef = visit_FunctionDef = visit_AsyncFunctionDef = scoped

    def add(self, method):
        self.sites[(self.path, '.'.join(self.names), method)] += 1

    def visit_Attribute(self, node):
        if node.attr in METHODS:
            self.add(node.attr)
        self.generic_visit(node)

    def visit_Constant(self, node):
        if isinstance(node.value, str) and node.value in METHODS:
            self.add(node.value)


@pytest.mark.parametrize('source,method', [
    ('_h = conn.set_progress_handler; _h(None, 1000)', 'set_progress_handler'),
    ('functools.partial(conn.set_trace_callback, None)', 'set_trace_callback'),
    ('handlers = [conn.set_authorizer]', 'set_authorizer'),
])
def test_scanner_counts_bound_callback_setters(source, method):
    actual = Counter()
    _Sites('synthetic.py', actual).visit(ast.parse(source))
    assert actual == Counter({('synthetic.py', '', method): 1})


def test_callback_sites_match_allowlist():
    actual = Counter()
    for folder, directories, files in os.walk(ROOT):
        directories[:] = [name for name in directories if not name.startswith('.') and name != '__pycache__'
                          and not (str(ROOT) == folder and name == 'tests')]
        for filename in sorted(files):
            if filename.endswith('.py'):
                path = Path(folder) / filename
                _Sites(path.relative_to(ROOT).as_posix(), actual).visit(ast.parse(path.read_text()))
    expected = Counter(entry[:3] for entry in ALLOWLIST)
    assert actual == expected, f'T1-24 callback sites changed: added={actual - expected}; removed={expected - actual}'
