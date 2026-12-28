"""Byte-level recall and consumer observations recorded on unchanged main.

Cell table (the per-caller settings are part of the public consumer contract):

Family              Tool (unit / detail / include / route)     Delta   As-of   Proactive
none                hits / snippets / all / FTS                FTS     LIKE    FTS
same-session        hits / answer_ready / verbatim / LIKE      LIKE    FTS     LIKE
three-sessions      sessions / snippets / all / FTS            FTS     FTS     FTS
current-history     hits / snippets / all / LIKE                LIKE    LIKE    FTS
mixed-stamps        hits / answer_ready / verbatim / FTS       FTS     LIKE    LIKE
event-order         hits / answer_ready / all / FTS            FTS     FTS*    FTS
window-60           hits / snippets / all / FTS and LIKE       FTS     LIKE    LIKE
cap-600             hits / answer_ready / verbatim / LIKE      LIKE    FTS     FTS
three-chunked       hits / answer_ready / all / FTS            FTS     FTS     FTS
three-sessions      hits / answer_ready / all / FTS, reply on, two hit slots
summary-sources     hits / answer_ready / summaries / vector
refill              hits / answer_ready / verbatim / FTS, delta cursor

Delta and as-of use hits / answer_ready / verbatim. Proactive uses hits /
snippets / all. These consumers pin adjacent replies off. The as-of column
passes recall's exact refs to the pack; * drives the compiler's own seen-ref
recall and as-of filtering together. Delta drives the pack's own retrieval
probe, then feeds its novel refs back into a follow-up pack.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

from hermes_lcm import engine as engine_module
from hermes_lcm import message_copy, tokens, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.vector_store import EmbeddingIdentity, VectorStore

# tool-three-chunked-FTS was recorded again for #3430: a store without summaries is not degraded; nothing else changed.
BASE = "43800ff1c6fb161167f99b1eeffe934f3ad129db"
FIXTURE = Path(__file__).with_name("fixtures") / "recall_copy_consumer_matrix_base.json"
CURRENT = "current"
NOW = 1_800_000_000.0
DAY = 86_400.0
JAN_1 = 1_704_067_200.0
AS_OF = "2024-01-16"


@dataclass(frozen=True)
class Cell:
    caller: str
    family: str
    route: str
    unit: str = "hits"
    detail: str = "answer_ready"
    include: str = "verbatim"
    adjacent: bool = False

    @property
    def name(self):
        suffix = "-adjacent" if self.adjacent else ""
        return f"{self.caller}-{self.family}-{self.route}{suffix}"


TOOL_CELLS = (
    Cell("tool", "none", "FTS", detail="snippets", include="all"),
    Cell("tool", "same-session", "LIKE"),
    Cell("tool", "three-sessions", "FTS", "sessions", "snippets", "all"),
    Cell("tool", "current-history", "LIKE", detail="snippets", include="all"),
    Cell("tool", "mixed-stamps", "FTS"),
    Cell("tool", "event-order", "FTS", include="all"),
    Cell("tool", "window-60", "FTS", detail="snippets", include="all"),
    Cell("tool", "window-60", "LIKE", detail="snippets", include="all"),
    Cell("tool", "cap-600", "LIKE"),
    Cell("tool", "three-chunked", "FTS", include="all"),
    Cell("tool", "three-sessions", "FTS", include="all", adjacent=True),
    Cell("tool", "summary-sources", "vector", include="summaries"),
    Cell("tool", "refill", "FTS"),
)
CONSUMER_ROUTES = {
    #                              Delta   As-of   Proactive
    "none":                        ("FTS", "LIKE", "FTS"),
    "same-session":                ("LIKE", "FTS", "LIKE"),
    "three-sessions":               ("FTS", "FTS", "FTS"),
    "current-history":              ("LIKE", "LIKE", "FTS"),
    "mixed-stamps":                 ("FTS", "LIKE", "LIKE"),
    "event-order":                  ("FTS", "FTS", "FTS"),
    "window-60":                    ("FTS", "LIKE", "LIKE"),
    "cap-600":                      ("LIKE", "FTS", "FTS"),
    "three-chunked":                ("FTS", "FTS", "FTS"),
}
CELLS = TOOL_CELLS + tuple(
    Cell(caller, family, route, detail="snippets", include="all")
    if caller == "proactive" else Cell(caller, family, route)
    for family, routes in CONSUMER_ROUTES.items()
    for caller, route in zip(("delta", "as-of", "proactive"), routes, strict=True)
)


class StandInProvider:
    provider_id = "mock"
    model_id = "mock-model"
    dim = 2

    def embed_query(self, text):
        return [1.0, 0.0]


def _seed_vectors(engine, chunks, summaries):
    if not chunks and not summaries:
        return
    config = engine._config
    provider = StandInProvider()
    vectors = VectorStore(config.database_path, config=config)
    try:
        if chunks:
            vectors.register_profile(provider.model_id, provider.provider_id, 2, task="chunk")
            revision = "binprescreen" if config.embedding_binary_prescreen else ""
            identity = EmbeddingIdentity.canonical(
                provider.provider_id, provider.model_id, revision, 2, "float32", "little", "chunk",
            )
            for store_id, index, start, end, vector in chunks:
                vectors.record_chunk_embedding(
                    f"{store_id}:{index}", provider.model_id, vector, store_id=store_id,
                    chunk_index=index, char_start=start, char_end=end, token_estimate=5,
                    identity=identity,
                )
        if summaries:
            vectors.register_profile(provider.model_id, provider.provider_id, 2)
            identity = vectors.capture_identity(provider.model_id, provider=provider.provider_id)
            for node_id, vector in summaries:
                vectors.record_embedding(
                    str(node_id), "summary", provider.model_id, vector, identity=identity,
                )
    finally:
        vectors.close()


def _seed(cell, engine):
    """Use public store writes with independent deterministic write and host times."""
    store = engine._store
    rows = {}
    chunks, summaries = [], []
    target = None
    # The mixed as-of cell includes an import without a host timestamp. Its
    # write time is nevertheless before the cutoff, so both rows can ground.
    clock = JAN_1 + 12 * DAY if (cell.caller, cell.family) == ("as-of", "mixed-stamps") else NOW - 4 * DAY
    keyword = "kanban sprint" if cell.route != "LIKE" else "kanban sprint 🦄"
    family_text = keyword
    if cell.family == "three-sessions":
        family_text += " question?"
    if cell.family == "event-order" and cell.caller == "as-of":
        family_text = "I live in Austin."

    def add(content, session, *, role="user", day=0):
        nonlocal clock
        clock += 60
        message = {"role": role, "content": content}
        if day is not None:
            message["timestamp"] = JAN_1 + day * DAY
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(time, "time", lambda: clock)
            store_id = store.append(session, message, conversation_id=session)
        rows[store_id] = (role, content)
        return store_id

    copy_ids = []
    match cell.family:
        case "none":
            add(f"{keyword} release wiring", "past-a", day=1)
            add(f"{keyword} regional calendar", "past-b", day=2)
        case "same-session":
            copy_ids = [add(family_text, "past", day=day) for day in (0, 1)]
        case "three-sessions":
            sessions = (CURRENT, "b", "c") if cell.adjacent else ("a", "b", "c")
            for session, answer in zip(sessions, ("Red", "Green", "Blue"), strict=True):
                copy_ids.append(add(family_text, session, day=1))
                add(f"{answer} is the answer.", session, role="assistant", day=2)
        case "current-history":
            copy_ids = [add(family_text, sid, day=day)
                        for sid, day in (("past", 1), (CURRENT, 2))]
        case "mixed-stamps":
            copy_ids = [add(family_text, "past-stamped", day=0),
                        add(family_text, "past-unstamped", day=None)]
        case "event-order":
            middle = ("The office has a cafeteria." if cell.caller == "as-of"
                      else f"{keyword} migration happened.")
            add(middle, "past-middle", day=10)
            copy_ids = [add(family_text, sid, day=day)
                        for sid, day in (("past-early", 0), ("past-late", 20))]
        case "window-60" | "cap-600":
            # The direct cap case places a target past the LIKE arm's fetched
            # batch. The three consumer cap cases isolate occurrence coverage.
            if cell.family == "window-60" or cell.caller == "tool":
                weak_term = "🦄" if cell.route == "LIKE" else "kanban"
                target = add(
                    f"The {weak_term} escalation is documented in the regional handbook.",
                    "target", day=0,
                )
            count = 60 if cell.family == "window-60" else 600
            day = 1 if cell.caller == "as-of" else None
            copy_ids = [add(family_text, f"copy-{i}", day=day) for i in range(count)]
        case "three-chunked":
            family_text = f"{keyword} project alpha. The {keyword} project beta."
            split = family_text.index(" The")
            for i in range(3):
                store_id = add(family_text, f"copy-{i}", day=i)
                copy_ids.append(store_id)
                chunks.extend([
                    (store_id, 0, 0, split, [1.0, 0.01 * i]),
                    (store_id, 1, split + 1, len(family_text), [1.0, 0.05 + 0.01 * i]),
                ])
        case "summary-sources":
            for i in range(3):
                sid = f"summary-{i}"
                text = family_text if i < 2 else "The unique escalation route is regional."
                store_id = add(text, sid, day=i)
                node_id = engine._dag.add_node(SummaryNode(
                    session_id=sid, depth=0, summary=f"Indexed notes {i}", token_count=12,
                    source_ids=[store_id], source_type="messages",
                    created_at=NOW - DAY, earliest_at=NOW - DAY, latest_at=NOW - DAY,
                ))
                summaries.append((node_id, [1.0, i * 0.15]))
                if i < 2:
                    copy_ids.append(store_id)
                else:
                    target = store_id
        case "refill":
            copy_ids = [add(family_text, sid, day=day)
                        for sid, day in (("first", 1), ("second", 2))]
        case _:
            raise ValueError(f"Unknown matrix family {cell.family}")

    # A distinct row makes the small delta cells exercise refill beyond a family.
    if cell.caller == "delta" or cell.family in {"refill", "current-history"}:
        add(f"{keyword} alternate maintenance topic", "other", day=3)
    message_copy.mark_copies(store)
    _seed_vectors(engine, chunks, summaries)
    return rows, copy_ids, target, keyword


def _recall_args(cell, keyword):
    args = {"query": keyword, "detail": cell.detail, "include": cell.include}
    if cell.family in {"summary-sources", "refill"}:
        args["limit"] = 2 if cell.family == "summary-sources" else 1
    if cell.adjacent:
        # A small current-session boost can switch the representative of a
        # fused family without making the current copy rank first on the base.
        args.update(limit=2, scope_bias=0.005)
    return args


def _ref(store_id, text):
    return {"exact_ref": f"lcm:{store_id}:0-{len(text)}", "quote": text}


def _reference_row(ref):
    return int(ref.split(":")[1])


def _evidence_view(response):
    assert "error" not in response, response
    retrieval = response.get("retrieval", {})
    return {
        "status": response["status"],
        "reason": response.get("reason_code"),
        "hits": [_hit_view(item) for key in ("evidence", "historical_evidence")
                 for item in response.get(key, [])],
        "novel_rows": [
            _reference_row(ref)
            for ref in response.get("novel_exact_refs", retrieval.get("novel_exact_refs", []))
        ],
        "excluded_rows": [
            _reference_row(item["exact_ref"]) for item in response.get("exclusions", [])
        ],
    }


def _hit_view(hit):
    fields = ("store_id", "session_id", "node_id", "role", "snippet", "exact_ref",
              "quote", "event_time", "score", "arms", "chunk_span", "adjacent_to",
              "duplicate_store_ids", "occurrences")
    view = {key: hit[key] for key in fields if key in hit}
    if "store_id" not in view and "exact_ref" in view:
        view["store_id"] = _reference_row(view["exact_ref"])
    return view


def _drive_tool(engine, cell, keyword):
    args = _recall_args(cell, keyword)
    if cell.family != "refill":
        tools.lcm_recall(args, engine=engine)
        return
    seen = []
    for _ in range(6):
        result = json.loads(tools.lcm_recall({**args, "seen_refs": seen}, engine=engine))
        novel = result["delta"]["novel_refs"]
        if not novel:
            assert result["delta"]["termination_reason"] == "no_novel_exact_ref"
            break
        assert not set(novel).intersection(seen)
        seen = [*seen, *novel]
    else:
        pytest.fail("The three-row delta cursor did not terminate")


def _drive_evidence(engine, cell, rows, copy_ids, keyword):
    if cell.caller == "as-of" and cell.family == "event-order":
        newest = copy_ids[-1]
        args = {
            "mode": "auto", "question": "Where do I live now?",
            "question_date": AS_OF, "baseline_refs": [_ref(newest, rows[newest][1])],
        }
        return [_evidence_view(json.loads(tools.lcm_compile_evidence(args, engine=engine)))]

    if cell.caller == "as-of":
        recall = json.loads(tools.lcm_recall({
            **_recall_args(cell, keyword), "seen_refs": [],
        }, engine=engine, delivery_unit="hits", delivery_order="score"))
        args = {
            "question": "What did I currently know about the plan?",
            "question_date": AS_OF,
            "baseline_refs": [{"exact_ref": hit["exact_ref"]} for hit in recall["hits"]],
        }
        return [_evidence_view(json.loads(tools.lcm_evidence_pack(args, engine=engine)))]

    seen = copy_ids[-1] if copy_ids and cell.family != "window-60" else max(rows)
    if cell.family == "window-60":
        seen = next(store_id for store_id in reversed(rows) if store_id not in copy_ids)
    args = {
        "question": f"How many {keyword} repairs did I complete?",
        "baseline_refs": [_ref(seen, rows[seen][1])],
        "budgets": {"max_retrieval_calls": 1, "max_novel_refs": 8},
    }
    first = json.loads(tools.lcm_evidence_pack(args, engine=engine))
    refs = first["retrieval"]["novel_exact_refs"]
    followup = json.loads(tools.lcm_evidence_pack({
        **args, "baseline_refs": [*args["baseline_refs"], *({"exact_ref": ref} for ref in refs)],
    }, engine=engine))
    return [_evidence_view(first), _evidence_view(followup)]


def _drive_proactive(engine, keyword):
    # Force one ordinary host compress call. The old tail gives the engine a leaf
    # to summarize with the stand-in, then the real assembly runs proactive recall.
    messages = [
        {"role": "user" if i % 2 == 0 else "assistant",
         "content": f"Earlier unrelated conversation turn {i} " + "padding " * 120}
        for i in range(6)
    ]
    messages.append({"role": "user", "content": keyword + " please"})
    assembled = engine.compress(messages, force=True)
    injections = []
    for message in assembled:
        for block in re.findall(r"<relevant-memories>.*?</relevant-memories>", message["content"], re.S):
            for value in re.findall(r"lcm_expand\(store_id=(\d+),", block):
                store_id = int(value)
                row = engine._store.get(store_id)
                injections.append({"store_id": store_id, "role": row["role"], "content": row["content"]})
    return injections


def observe(cell, path, mode="off"):
    """Drive the same public APIs regardless of which checkout supplied them."""
    config = LCMConfig(
        database_path=str(path / "matrix.db"),
        embeddings_enabled=cell.caller == "proactive" or cell.family in {"three-chunked", "summary-sources"},
        embedding_provider="mock", embedding_model="mock-model", embedding_query_timeout_s=2.0,
        proactive_recall_enabled=cell.caller == "proactive", proactive_recall_min_score=0.001,
        recall_delivery_unit="session" if cell.unit == "sessions" else "hits",
        recall_adjacent_reply=cell.adjacent, fresh_tail_count=2, leaf_chunk_tokens=300,
        temporal_rollups_enabled=False,
    )
    config.recall_hide_copies = mode
    recalls = []
    lcm_recall = tools.lcm_recall

    def record_recall(args, **kwargs):
        raw = lcm_recall(args, **kwargs)
        result = json.loads(raw)
        assert "error" not in result and not result.get("timeout"), result
        recalls.append(raw)
        return raw

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(time, "time", lambda: NOW)
        patch.setattr(tokens, "_get_encoder", lambda: None)
        patch.setattr(engine_module, "_get_encoder", lambda: None)
        patch.setattr(tools, "resolve_provider", lambda _config: StandInProvider())
        patch.setattr(engine_module, "summarize_with_escalation", lambda **_kwargs: ("Earlier unrelated discussion.", 1))
        patch.setattr(tools, "lcm_recall", record_recall)
        engine = engine_module.LCMEngine(config=config, hermes_home=str(path / "home"))
        try:
            engine.on_session_start(CURRENT, platform="cli", conversation_id=CURRENT, context_length=8000)
            rows, copy_ids, target, keyword = _seed(cell, engine)
            evidence, injected = [], []
            if cell.caller == "tool":
                _drive_tool(engine, cell, keyword)
            elif cell.caller == "proactive":
                injected = _drive_proactive(engine, keyword)
            else:
                evidence = _drive_evidence(engine, cell, rows, copy_ids, keyword)
            assert recalls, f"{cell.name} never called public recall"
            return {
                "target": target,
                "recall": recalls,
                "injected": injected,
                "evidence": evidence,
            }
        finally:
            engine.shutdown()



def digest(record):
    # The strings within "recall" are the public responses as serialized by the tool.
    raw = json.dumps(record, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


NON_AGENT_CELLS = tuple(cell for cell in CELLS if cell.caller != "tool")


@pytest.mark.parametrize("cell", CELLS, ids=lambda cell: cell.name)
def test_recall_copy_consumer_matrix(cell, tmp_path):
    recording = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert recording["base_commit"] == BASE
    assert len(recording["cells"]) == len(CELLS)
    assert digest(observe(cell, tmp_path)) == recording["cells"][cell.name]


@pytest.mark.parametrize("cell", NON_AGENT_CELLS, ids=lambda cell: cell.name)
def test_internal_consumers_ignore_copy_setting(cell, tmp_path):
    recording = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert digest(observe(cell, tmp_path, "all")) == recording["cells"][cell.name]
