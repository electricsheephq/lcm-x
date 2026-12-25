"""Offline P plumbing probes; no model or corpus calls."""
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import tests.conftest  # noqa: F401 - same package bootstrap as existing FMP tests

from bench.fmp import delivery, dev, mcp_reader, run
from tests import test_lcm_recall

recall_engine = test_lcm_recall.recall_engine


def test_single_does_not_reread(tmp_path, monkeypatch):
    # RED: base calls get_batch and loses supplied content/time.
    payload = {"provenance": {"delivery": {"unit": "session"}}, "hits": [
        {"store_id": 1, "role": "user", "content": "Alice: Alice: image caption"}]}
    monkeypatch.setattr(delivery, "dispatch", lambda *a: json.dumps(payload))
    engine = SimpleNamespace(_store=SimpleNamespace(get_batch=Mock(side_effect=AssertionError("reread"))))
    text, raw = delivery.single(SimpleNamespace(question="needle"), engine, {"1": "Alice"})
    assert text == "[unknown] Alice: Alice: image caption"
    assert json.loads(raw) == payload


def test_agentic_reserve_and_raw_forwarding(monkeypatch, tmp_path):
    # RED: base's 8k reservation admits a tool round where 16k must force final.
    engine = SimpleNamespace(_config=SimpleNamespace(recall_delivery_unit="session"))
    monkeypatch.setattr(delivery, "schemas", lambda e: [{"type": "function"}])
    choices = []
    class Reader:
        def call(self, reader, messages, records, **kw):
            choices.append(kw["tool_choice"])
            records.append({"status": "ok", "input_tokens": 1})
            return {"content": "done"}
    q = SimpleNamespace(qid="q", qtype="x", question="needle", question_date="")
    delivery._answer(q, "agentic", Reader(), "fixture", engine, {}, 12, 20000, [], "speaker", "plain")
    assert choices == ["none"]
    raw = '{"provenance":{"delivery":{"unit":"session"}},"hits":[]}'
    monkeypatch.setattr(delivery, "dispatch", lambda *a: raw)
    spec = {"max_calls": 1, "question": {"question_date": ""}}
    reader = mcp_reader.Reader(spec, engine, [], tmp_path / "log.jsonl")
    assert reader.call("lcm_recall", {}) == (raw, False)
    assert json.loads(reader.log.read_text())["output_bytes"] == len(raw.encode())


@pytest.mark.parametrize("cross", [False, True])
def test_score_separates_p_axis(tmp_path, cross):
    # RED on initial P candidate and original base: P arms collide.
    from bench.fmp import score
    from bench.fmp.tests.test_score_commits import COMMITS, arm
    runs = [arm(tmp_path, f"{i}-{unit}", commit, [True], **(
        dict(delivery_unit=unit, delivery_budget=16000) if unit == "session" else {}))
        for i, commit in enumerate(COMMITS if cross else COMMITS[:1]) for unit in ("hits", "session")]
    result = score.score(runs, tmp_path / "score", pair_across_commits=cross)
    assert len(result["arms"]) == (4 if cross else 2)
    assert len(result["paired"]) == (2 if cross else 1)


def test_score_does_not_pair_changed_p_across_commits(tmp_path):
    # RED: initial candidate pairs hits against session as an equivalent arm.
    from bench.fmp import score
    from bench.fmp.tests.test_score_commits import COMMITS, arm
    runs = [arm(tmp_path, "hits", COMMITS[0], [True]), arm(tmp_path, "session", COMMITS[1], [True],
        delivery_unit="session", delivery_budget=16000)]
    assert not score.score(runs, tmp_path / "score", pair_across_commits=True)["paired"]


def test_judge_default_hits_rejects_session_identity(tmp_path, monkeypatch):
    # RED: initial candidate reaches judging without checking the requested P.
    from bench.fmp import common
    args = run.parser().parse_args(["judge", "--split-label", "synthetic", "--store-root", str(tmp_path),
        "--output", str(tmp_path), "--delivery", "single"])
    monkeypatch.setattr(run, "commit", lambda _: "fixture")
    manifest = dict(dataset_sha256="d", id_list_sha256="i", split_label="synthetic", question_ids=["0"],
        prompts_sha256=run.prompt_hashes(), harness_commit="fixture", lcmx_commit="fixture",
        harness_tree_sha256=common.sha(b"".join(p.read_bytes() for p in sorted(Path(run.__file__).parent.glob("*.py")))),
        store_text="speaker-prefix", hit_label="speaker", delivery_unit="session", delivery_budget=16000)
    (tmp_path / "run-manifest.json").write_text(json.dumps(manifest))
    def admitted(_):
        raise AssertionError("mismatched P identity admitted")
    monkeypatch.setattr(run, "specs", admitted)
    with pytest.raises(ValueError, match="identity mismatch"):
        next(run.run(args, None, [SimpleNamespace(qid="0")], "d", "i", {}, None))



def test_fix1_effective_delivery(recall_engine, monkeypatch):
    from hermes_lcm import tools
    recall_engine._config.recall_delivery_unit = "session"
    monkeypatch.setattr(tools, "lcm_recall", lambda *a, **kw: '{"hits":[]}')
    with pytest.raises(RuntimeError, match="delivery"):
        delivery.dispatch("lcm_recall", {"query": "needle"}, recall_engine)


def test_a_checkout_without_session_delivery_is_refused_without_retrieval(recall_engine, monkeypatch):
    # v0.36.0 took session delivery out: the arm runs on v0.35.0 and older.
    from hermes_lcm import tools
    probe = Mock(side_effect=AssertionError("unreported recall"))
    monkeypatch.setattr(tools, "lcm_recall", probe)
    with pytest.raises(delivery.DeliveryMismatch, match="unavailable"):
        delivery.session_mode(recall_engine)
    probe.assert_not_called()


def test_fix1_old_checkout_manifest(recall_engine, tmp_path, monkeypatch):
    args = run.parser().parse_args(["answer", "--split-label", "fixture", "--store-root", str(tmp_path),
        "--output", str(tmp_path), "--delivery-unit", "session"])
    recall_engine._config = SimpleNamespace(**{k: v for k, v in vars(recall_engine._config).items()
                                              if k != "recall_delivery_unit"})
    monkeypatch.setattr(run, "specs", lambda _: [])
    client = SimpleNamespace(openrouter=SimpleNamespace(metadata={m: {} for m in run.READERS}))
    @contextmanager
    def opened(q):
        yield recall_engine, None
    with pytest.raises((ValueError, RuntimeError), match="delivery"):
        next(run.run(args, client, [SimpleNamespace(qid="q")], "d", "i", {}, SimpleNamespace(engine=opened, generation="fixture")))
    assert not (tmp_path / "run-manifest.json").exists()



def test_fix1_mcp_mismatch_invalidates_row(tmp_path):
    log = tmp_path / "mcp.jsonl"
    log.write_text('{"fatal":"DeliveryMismatch"}\n')
    class Client:
        def agentic(self, reader, messages, records, server, **kwargs):
            records.append({"mcp_log": str(log)})
            return {"content": "unsupported evidence must not be scored"}
    q = SimpleNamespace(qid="q", qtype="x", question="needle", question_date="")
    with pytest.raises(RuntimeError, match="delivery"):
        delivery.harness_agentic(q, Client(), "fixture", {}, [])
