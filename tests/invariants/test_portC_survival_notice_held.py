"""Step C of the uid port (refs #2815): main's #2877 out-of-view notice reads the uid map's held placeholder versions.

With uid recognition on, a kept pruned tool placeholder maps to its canonical full output and the stored placeholder
version is only in the map's ``held``. The list shows the placeholder's bytes, so the notice must name the full output
(out of view, uncovered) and not the placeholder version (in view)."""
import re

from hermes_lcm import survival_fit
from tests.invariants.test_issue_2781_placeholder_walk import PRUNED, _far_store, _mode, _open
from tests.test_issue_581_582_store_complete_survival import _covered, summaries  # noqa: F401


def _named(notice):
    return {int(m) + 1 for m in re.findall(r"after_store_id=(\d+)", notice or "")}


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
