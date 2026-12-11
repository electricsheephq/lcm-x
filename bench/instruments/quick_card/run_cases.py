"""Run #3466 occurrence probes on one pinned product tree per process."""

import argparse
import json
import os
import subprocess
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

from bench.instruments.quick_card import cases_3466, overlay, p2, run, truth


class Reading(overlay.Overlay):
    def classify(self, event, engine, messages):
        result, source = super().classify(event, engine, messages)
        if self.location["phase"] == "cold":
            snap = self.snapshot(engine._store._conn, engine)
            self.rows = [
                {"verdict": row.verdict, "evidence": row.evidence, "reason": row.reason,
                 "store_id": snap.bindings.get(row.target, {}).get("store_id")}
                for row in result.rows
            ]
        return result, source


def drive(case, mode, root, modules, kit, observer):
    config_module, engine_module = modules
    home, db = root / "home", root / "lcm.db"
    home.mkdir(parents=True)
    if mode != "no-ids":
        run.rt.host_state_db(home, [kit["target"]["session_id"]])
    config = run.rt.config_for(config_module, db)
    first, cold = cases_3466.deliveries(case, mode)
    shadow = p2.Observation(False)
    shadow.overlay = observer
    checkpoints, receipts = shadow.checkpoints, []
    with observer.installed() if observer else nullcontext():
        for phase, messages in (("first", first[:case.committed]), ("cold", cold)):
            engine = run.rt.engine(engine_module, config, kit, home)
            inserted = truth.commit_probe(engine)
            try:
                delivered = deepcopy(messages)
                with run.observe_ingest(shadow, engine, delivered, 1 + (phase == "cold"), phase):
                    engine.ingest(delivered)
                stored = {r["store_id"]: r for r in engine._store.get_session_messages(engine.current_session_id)}
                receipts.append((inserted, stored))
                if phase == "cold":
                    mapped = engine._get_store_id_map_for_messages(delivered, exclude_store_ids=set(inserted.values()))
                    incoming_keys, stored_keys = truth.content_identities(engine, messages, stored)
            finally:
                engine._store.close()  # No session-end or pending-tail flush.
    (original, before), (inserted, after) = receipts
    assert set(original.values()) == before.keys()
    assert set(inserted.values()) == after.keys() - before.keys()
    expected = truth.expected(case, first, cold, original, before)
    bound = {i: mapped[id(row)] for i, row in enumerate(delivered)
             if i not in inserted and mapped.get(id(row)) in before}
    engine_keys = set(stored_keys.values())
    engine_copies = {i for i, key in enumerate(incoming_keys) if key in engine_keys}
    result = {"engine": truth.score(expected, inserted, bound, engine_copies)}
    if case.name.endswith("-stamped"):
        new_user = next(i for i, row in enumerate(cold) if case.script[i] is None and row["role"] == "user")
        prior_stamp = next(row["observed_at"] for row in before.values() if row["role"] == "user")
        new_stamp = after.get(inserted.get(new_user), {}).get("observed_at")
        result["host_time"] = {"phase1_observed_at": prior_stamp, "expected": cold[new_user]["timestamp"],
                               "new_observed_at": new_stamp, "preserved": new_stamp == cold[new_user]["timestamp"]}
    if observer and hasattr(observer, "rows"):
        rows = observer.rows
        assert len(rows) == len(expected)
        writes = {i: f"new-{i}" for i, row in enumerate(rows) if row["verdict"] == "new"}
        binds = {i: row["store_id"] for i, row in enumerate(rows) if row["store_id"] is not None}
        candidate_keys = {stored_keys[store_id] for store_id in before} | {incoming_keys[i] for i in writes}
        candidate_copies = {i for i, key in enumerate(incoming_keys) if key in candidate_keys}
        result["p2"] = truth.score(expected, writes, binds, candidate_copies) | {"verdicts": dict(Counter(r["verdict"] for r in rows)),
            "readings": rows, "rank5": [i for i, row in enumerate(rows) if row["evidence"] == "rank5"
                                      and cold[i]["role"] == "user" and cold[i].get("timestamp") is None
                                      and (before.get(row["store_id"]) or {}).get("observed_at") is not None]}
    if observer:
        result["observer_errors"] = observer.errors
    return result, checkpoints


def table(rows):
    lines = ["| Case | Size (bytes) | ID mode | Engine B1 (occurrence/content) / B2 | P2 new/skip/replay | "
             "P2 B1/B2 | B3 | Rank 5 | New user host time preserved |",
             "| --- | ---: | --- | --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        engine, candidate = row["engine"], row.get("p2", {})
        verdicts = "/".join(str(candidate["verdicts"].get(v, 0)) for v in p2.VERDICTS) if candidate else "—"
        split = f'{engine["B1"]} ({engine["B1_occurrence_only"]}/{engine["B1_content_level"]}) / {engine["B2"]}'
        lines.append(f'| {row["case"]} | {row["size"] or "—"} | {row["id_mode"]} | {split} | '
                     f'{verdicts} | {candidate.get("B1", "—")}/{candidate.get("B2", "—")} | '
                     f'{row.get("B3", "—")} | {candidate.get("rank5") or "—"} | '
                     f'{row.get("host_time", {}).get("preserved", "—")} |')
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cases", nargs="+", default=["all"])
    parser.add_argument("--id-mode", choices=cases_3466.ID_MODES)
    parser.add_argument("--allow-engine-loss", action="store_true", help="G0 withdrawn-alias control only")
    args = parser.parse_args(argv)
    catalog = {case.name: case for case in cases_3466.cases()}
    names = list(catalog) if args.cases == ["all"] else ",".join(args.cases).split(",")
    if set(names) - catalog.keys() or len(set(names)) != len(names):
        parser.error("--cases must name distinct probes or all")
    out, tree = run.rt.plain_dir(args.out), args.tree.resolve()
    if out.resolve().is_relative_to(tree):
        parser.error("--out must be outside the product tree")
    out.mkdir(parents=True)
    run.isolate(Path(os.environ["HOME"]), {})
    commit = subprocess.check_output(["git", "-C", str(tree), "rev-parse", "HEAD"], text=True).strip()
    kit = run.rt.load_kit()
    kit["target"].update(session_id="payload-session", conversation_id="payload-conversation",
                         platform="telegram", context_length=200_000)
    modules = run.rt.load(tree, kit)[:2]
    rows = []
    for name in names:
        case = catalog[name]
        for mode in [args.id_mode] if args.id_mode else cases_3466.ID_MODES:
            uid = cases_3466.ID_MODES[mode]
            os.environ["LCM_HOST_MESSAGE_UID"] = uid
            root = out / name / mode
            result, active = drive(case, mode, root / "on", modules, kit, Reading(uid_mode=uid))
            stopped = result["engine"]["B1_content_level"] > 0 and not args.allow_engine_loss
            if not stopped:
                _, baseline = drive(case, mode, root / "off", modules, kit, None)
                fault, failing = drive(case, mode, root / "failing", modules, kit, Reading(True, uid_mode=uid))
                result["B3"] = active == baseline == failing and bool(fault["observer_errors"])
            rows.append({"case": name, "size": case.size, "id_mode": mode, **result})
            (out / "card.json").write_text(json.dumps({"commit": commit, "rows": rows}, indent=2) + "\n")
            (out / "card.md").write_text(table(rows))
            if stopped:
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
