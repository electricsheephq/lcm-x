"""Step C of the uid port (refs #2815): main's #2877 out-of-view notice reads the uid map's held placeholder versions.

With uid recognition on, a kept pruned tool placeholder maps to its canonical full output and the stored placeholder
version is only in the map's ``held``. The list shows the placeholder's bytes, so the notice must name the full output
(out of view, uncovered) and not the placeholder version (in view)."""
import re

from hermes_lcm import engine as engine_module
from hermes_lcm import survival_fit
from tests.invariants.test_issue_2781_placeholder_walk import PAD, PRUNED, _far_store, _group, _mode, _open
from tests.test_issue_581_582_store_complete_survival import _covered, summaries  # noqa: F401


def _named(notice):
    """Every store id the notice names: each range is "after_store_id=<first - 1> limit=<n> to <last>"."""
    named = set()
    for before, last in re.findall(r"after_store_id=(\d+) limit=\d+ to (\d+)", notice or ""):
        named.update(range(int(before) + 1, int(last) + 1))
    return named


def test_notice_names_the_full_output_not_the_held_placeholder(tmp_path, monkeypatch, summaries):  # noqa: F811
    _mode(monkeypatch, "on")
    with _open(tmp_path / "store") as engine:
        view, _units, _canonical, _resolve, _proofs, _after = _far_store(engine)
        ids = engine._get_store_id_map_for_messages([m for m in view if m.get("role") != "system"])
        held = dict(getattr(ids, "held", {}))
        kept = [ids.get(id(m)) for m in view if m.get("content") == PRUNED]
        assert held and any(target in held.values() for target in kept), (held, kept)
        nodes = {node.node_id for node in engine._dag.get_session_nodes("S")}
        notice = survival_fit.survival_fit_notice(engine, view, nodes)
        covered = set(_covered(engine))
        named = _named(notice)
        for version, canonical in held.items():
            if canonical in kept and canonical not in covered:
                assert canonical in named, (notice, held, kept)
                assert version not in named, (notice, held, kept)


def test_a_carrier_split_copy_keeps_the_held_versions(tmp_path, monkeypatch, summaries):  # noqa: F811
    # _survival_cut re-forms a carrier that ends the kept prefix and extends its store-id map for the notice;
    # the extended map must keep the uid map's held versions, or the notice names the placeholder again.
    _mode(monkeypatch, "on")
    with _open(tmp_path / "store") as engine:
        view, _units, _canonical, _resolve, _proofs, _after = _far_store(engine)
        ids = engine._get_store_id_map_for_messages([m for m in view if m.get("role") != "system"])
        held = dict(getattr(ids, "held", {}))
        extended = survival_fit._extend_store_ids(ids, id(object()), 10**9)
        assert dict(getattr(extended, "held", {})) == held and held
        assert not hasattr(survival_fit._extend_store_ids({1: 2}, 3, 4), "held")
        kept = [ids.get(id(m)) for m in view if m.get("content") == PRUNED]
        nodes = {node.node_id for node in engine._dag.get_session_nodes("S")}
        named = _named(survival_fit.survival_fit_notice(engine, view, nodes, store_ids=extended))
        covered = set(_covered(engine))
        for version, canonical in held.items():
            if canonical in kept and canonical not in covered:
                assert canonical in named and version not in named, (named, held, kept)


def test_notice_names_the_full_output_with_only_a_canonical_binding(tmp_path, monkeypatch):
    _mode(monkeypatch, "on")
    with _open(tmp_path / "store") as engine:
        caller, result = _group("canonical-only", 1)
        engine.ingest([caller, result])
        bindings = engine._store.host_uid_bindings_for(
            engine._host_uid_lineage_key()[0], {result["message_uid"]})
        (canonical, kind), = bindings[result["message_uid"]]
        assert kind == "canonical"

        placeholder = dict(result, content=PRUNED)
        view = [caller, placeholder]
        ids = engine._get_store_id_map_for_messages(view)
        assert ids[id(placeholder)] == canonical and ids.held == {}
        assert survival_fit.survival_fit_notice(engine, view, (), store_ids=dict(ids)) is None

        notice = survival_fit.survival_fit_notice(engine, view, (), store_ids=ids)
        assert _named(notice) == {canonical}


def test_survival_cut_with_a_carrier_head_names_the_full_output(tmp_path, monkeypatch, summaries):  # noqa: F811
    # Delta review 2 of step C: drive _survival_cut itself with a verified carrier ending the kept prefix, so a
    # revert of either carrier-split copy to a plain dict fails here (the helper cell alone would stay green).
    _mode(monkeypatch, "on")
    with _open(tmp_path / "store") as engine:
        view, _units, _canonical, _resolve, _proofs, _after = _far_store(engine)
        node = engine._dag.get_session_nodes("S")[-1]
        opening = next(row for row in engine._store.get_session_messages("S", limit=1000)
                       if row["content"].startswith("opening"))
        carrier = {"role": "user", "content": engine_module._summary_part_text(node) + "\n\n" + opening["content"]}
        older = [{"role": "user", "content": "older" + PAD * 6}, {"role": "assistant", "content": "oldreply" + PAD * 6}]
        result = [carrier, *older, *view[1:]]
        ids = engine._get_store_id_map_for_messages([m for m in view if m.get("role") != "system"])
        held = dict(getattr(ids, "held", {}))
        ids[id(carrier)] = int(opening["store_id"])
        assert engine._carried_user_text(carrier, ids.get(id(carrier))) == opening["content"] and held
        engine._survival_view_read = None
        cut = engine._survival_cut(result, 1, engine._survival_measure(result) - 50, True, "test", ids, True)
        assert cut is not None
        fitted, _count, _cut_ids, _projected, notice = cut
        still = [ids.get(id(m)) for m in fitted if m.get("content") == PRUNED]
        assert still
        covered, named = set(_covered(engine)), _named(notice)
        for version, canonical in held.items():
            if canonical in still and canonical not in covered:
                assert canonical in named and version not in named, (sorted(named), held)
