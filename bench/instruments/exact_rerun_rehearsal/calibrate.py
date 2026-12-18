"""Grow the fixture until host dispatch delivers a target on its second try."""

from dataclasses import replace

from .draw import literal_targets
from .fixture import HEAVY
from .recall import Stub, call, host_engine, observe, wait_idle


def calibration(home, guard, attempts, test_limit):
    def probe(store, dag, config, rows, size):
        config = replace(config, recall_exact_rerun_enabled=True,
                         recall_query_timeout_s=test_limit or config.recall_query_timeout_s)
        engine = host_engine(store, dag, config, home)
        stub = Stub(config.embedding_provider, config.embedding_model, 2, (1.0, 0.0))
        targets = literal_targets(store._conn, HEAVY)
        with observe({stub.model_id: stub}):
            measurements = []
            for i, query in enumerate(HEAVY):
                wait_idle()
                measurements.append(call(engine, {"index": i, "query": query, "targets": set(targets[query])}, "on", 1))
                if success := measurements[-1]["fts_runs"] == ["capped", "ok"] and bool(measurements[-1]["target_ranks"]):
                    break
            wait_idle()
        guard.check()
        attempts.append({"dense_rows": rows, "bytes": size, "probes": measurements})
        return success

    return probe
