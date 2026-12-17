"""Grow the fixture until its actual host-dispatched FTS call is cut."""

from dataclasses import replace

from .fixture import HEAVY
from .recall import Stub, call, host_engine, observe


def calibration(home, guard, attempts):
    def probe(store, dag, config, rows, size):
        engine = host_engine(store, dag, replace(config, recall_exact_rerun_enabled=False), home)
        stub = Stub(config.embedding_provider, config.embedding_model, 2, (1.0, 0.0))
        with observe({stub.model_id: stub}):
            measurements = [call(engine, {"index": i, "query": query, "targets": set()}, "off", 1)
                            for i, query in enumerate((HEAVY[0], HEAVY[-1]))]
        guard.check()
        attempts.append({"dense_rows": rows, "bytes": size, "probes": measurements})
        return all(row["cut"] for row in measurements)

    return probe
