import runpy
import sys
from copy import deepcopy
from types import SimpleNamespace

from bench.instruments.quick_card import cases_3466 as probes, run


def test_invariant_deliveries(monkeypatch, tmp_path):
    observed = []
    monkeypatch.setitem(sys.modules, "hermes_lcm.externalize",
                        SimpleNamespace(extract_externalized_ref=lambda content: content))
    monkeypatch.setitem(sys.modules, "tests.test_ingest_protection", SimpleNamespace(
        _engine=lambda _: SimpleNamespace(ingest=observed.append, _store=SimpleNamespace(close=lambda: None)),
    ))
    namespace = runpy.run_path(str(run.rt.REPO / "tests/invariants/test_issue_3466_reused_call_id_new_turn.py"))
    invariant = namespace["test_cold_bind_stores_whole_new_screenshot_turn"]
    monkeypatch.setitem(invariant.__globals__, "_rows",
                        lambda _: [{"content": len(observed[0][2]["content"][1]["image_url"]["url"]) > 100}] * 4
                        if len(observed) == 1 else [{}] * 8)
    monkeypatch.setitem(invariant.__globals__, "_assert_new_turn_stored", lambda *_: None)
    catalog = {case.name: case for case in probes.cases()}
    for param in invariant.pytestmark[0].args[1]:
        observed.clear()
        invariant(tmp_path, *param.values)
        case = catalog[param.id]
        assert [case.first, case.cold] == observed
        stamped = deepcopy(observed)
        stamped[1][-4]["timestamp"] = probes.STAMP + 1
        assert [catalog[param.id + "-stamped"].first, catalog[param.id + "-stamped"].cold] == stamped


def test_each_case_and_uid_variant_builds():
    cases = list(probes.cases())
    assert len({c.name for c in cases}) == len(cases) == 24
    for case in cases:
        assert len(case.cold) == len(case.script)
        for mode in probes.ID_MODES:
            first, cold = probes.deliveries(case, mode)
            assert len(first) == len(case.first)
            assert len(cold) == len(case.cold)
            for row, index in zip(cold, case.script, strict=True):
                if mode == "no-ids":
                    assert "message_uid" not in row
                elif index is not None:
                    text_form = isinstance(first[index]["content"], list) and isinstance(row["content"], str)
                    assert (row["message_uid"] != first[index]["message_uid"]) == (text_form and mode.endswith("-fresh"))
