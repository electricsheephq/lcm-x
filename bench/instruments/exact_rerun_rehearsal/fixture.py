"""Generate a small balanced fixture and extend its real FTS workload."""

import json
import sqlite3
from contextlib import closing

from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.store import MessageStore
from hermes_lcm.vector_store import VectorStore

PROVIDER = "rehearsal-stub"
MODEL = "rehearsal-two"
HEAVY = tuple(f"inventory_{2041 + i}_x9" for i in range(16))
MAX_BYTES = 300_000_000
SESSIONS = tuple(f"generated-session-{i:02}" for i in range(40))


def word(number):
    return "".join(chr(97 + (number // 26**power) % 26) for power in (2, 1, 0))


PHRASES = tuple((f"amber {word(i)} headland", f"violet {word(i)} foothill") for i in range(len(HEAVY)))


def seed(store, dag, config):
    for band, frequency in enumerate((1, 3, 10, 52)):
        for index in range(frequency):
            messages = [
                {
                    "role": "user",
                    "content": f"tag{band}{word(i)}_42. auroral {word(band * 100 + i)} headland.",
                }
                for i in range(60)
            ]
            store.append_batch(SESSIONS[index % len(SESSIONS)], messages, source="chat")

    queries = (*HEAVY, *(f'"{p}"' for pair in PHRASES for p in pair),
               '"auroral aaa headland"', "general planning notes")
    for i, query in enumerate(queries):
        call_id = f"synthetic-call-{i}"
        store.append_batch(SESSIONS[i % len(SESSIONS)], [
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": call_id, "type": "function",
                "function": {"name": "lcm_recall", "arguments": json.dumps({"query": query})},
            }]},
            {"role": "tool", "content": json.dumps({"query": query, "hits": []}), "tool_call_id": call_id,
             "tool_name": "lcm_recall"},
        ], source="chat")

    content = "Neutral semantic anchor for vector retrieval."
    sid = SESSIONS[-1]
    source = store.append(sid, {"role": "user", "content": content}, source="chat")
    stamp = 1_800_000_000.0
    node = dag.add_node(SummaryNode(
        session_id=sid, depth=0, summary="Background planning notes",
        token_count=4, source_token_count=8, source_ids=[source], source_type="messages",
        created_at=stamp, earliest_at=stamp, latest_at=stamp,
    ))
    with closing(VectorStore(store.db_path, config=config)) as vectors:
        vectors.register_profile(MODEL, PROVIDER, 2)
        identity = vectors.capture_identity(MODEL, provider=PROVIDER)
        vectors.record_embedding(str(node), "summary", MODEL, [1.0, 0.0], identity=identity)
        vectors.register_profile(MODEL, PROVIDER, 2, task="chunk")
        identity = vectors._identity_from_profile(vectors._resolve_chunk_profile(MODEL, provider=PROVIDER))
        vectors.record_chunk_embedding(
            str(source), MODEL, [1.0, 0.0], store_id=source, chunk_index=0,
            char_start=0, char_end=len(content), token_estimate=8, identity=identity,
        )


def extend(store, first, rows, repeats):
    for i, query in enumerate(HEAVY):
        factor = 1.15 ** i
        start, end = round(first * factor), round(rows * factor)
        if end > start:
            dense = ". ".join((query, *PHRASES[i])) + ". "
            batch = [{"role": "user", "content": dense * repeats}] * 128
            for offset in range(start, end, len(batch)):
                store.append_batch(SESSIONS[i], batch[:end - offset], source="chat")


def build(db, home, rows, repeats, probe=None):
    if db.exists():
        raise FileExistsError
    config = LCMConfig(database_path=str(db), embeddings_enabled=True,
                       embedding_provider=PROVIDER, embedding_model=MODEL)
    db.parent.mkdir(parents=True, exist_ok=True)
    with (
        closing(MessageStore(db, ingest_protection_config=config, hermes_home=home)) as store,
        closing(SummaryDAG(db)) as dag,
    ):
        conn = store._conn
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
        conn.execute(f"PRAGMA max_page_count={MAX_BYTES // page_size}")
        seed(store, dag, config)
        first = 0
        while True:
            try:
                extend(store, first, rows, repeats)
            except sqlite3.OperationalError as error:
                if probe is None or error.sqlite_errorcode != sqlite3.SQLITE_FULL:
                    raise
                return None
            if probe is None:
                return rows
            size = conn.execute("PRAGMA page_count").fetchone()[0] * page_size
            if probe(store, dag, config, rows, size):
                return rows
            next_rows = min(rows * 2, rows + int((MAX_BYTES - size) * (rows / size)))
            if next_rows <= rows:
                return None
            first, rows = rows, next_rows
