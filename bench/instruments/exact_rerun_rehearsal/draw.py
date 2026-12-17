"""Draw the fixed, balanced query set and scan literal message targets."""

import json
import random
import re
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256

from hermes_lcm.search_query import extract_quoted_phrases, is_identifier_shaped_query

from .read import BANDS, QUOTAS, SEED
IDENTIFIERS = re.compile(r"\w+(?:[.-]\w+)*")
PHRASE_WORDS = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")


def kind_of(query):
    if extract_quoted_phrases(query):
        return "quoted"
    if is_identifier_shaped_query(query):
        return "identifier"
    return None


def band_of(count):
    if count <= 1:
        return "1" if count else "0"
    if count <= 5:
        return "2–5"
    return "6–50" if count <= 50 else ">50"


def historical(conn):
    sql = "SELECT tool_calls FROM messages WHERE tool_calls IS NOT NULL ORDER BY store_id"
    for (calls_json,) in conn.execute(sql):
        for call in json.loads(calls_json):
            if not isinstance(call, dict):
                continue
            function = call.get("function", call)
            if not isinstance(function, dict) or function.get("name") != "lcm_recall":
                continue
            args = function.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    continue
            query = args.get("query") if isinstance(args, dict) else None
            if isinstance(query, str) and (kind := kind_of(query.strip())):
                yield query.strip(), kind


def messages(conn):
    return conn.execute("SELECT store_id, content FROM messages WHERE content IS NOT NULL ORDER BY store_id")


@lru_cache(maxsize=256)
def candidates(text):
    identifiers = {value for value in IDENTIFIERS.findall(text) if is_identifier_shaped_query(value)}
    words = list(PHRASE_WORDS.finditer(text))
    phrases = set()
    for start in range(len(words)):
        for end in range(start + 1, min(start + 5, len(words))):
            gap = text[words[end - 1].end():words[end].start()]
            if gap != " ":
                break
            if end - start >= 2:
                phrases.add('"' + text[words[start].start():words[end].end()] + '"')
    return identifiers, phrases


def literal(query):
    return query.replace('"', "")


def literal_targets(conn, queries):
    needles = defaultdict(list)
    for query in queries:
        needles[literal(query)].append(query)
    prefixes = defaultdict(list)
    for needle in needles:
        prefixes[needle[:4]].append(needle)
    if not prefixes:
        return {}
    alternatives = "|".join(re.escape(key) for key in sorted(prefixes, key=lambda x: (-len(x), x)))
    # Try all overlapping occurrences, including short identifier prefixes.
    pattern = re.compile(f"(?=({alternatives}))")
    lengths = sorted({len(prefix) for prefix in prefixes})

    @lru_cache(maxsize=256)
    def matched(text):
        found = set()
        for match in pattern.finditer(text):
            start = match.start()
            for length in lengths:
                for needle in prefixes.get(text[start:start + length], ()):
                    if text.startswith(needle, start):
                        found.add(needle)
            if len(found) == len(needles):
                break
        return found

    ids = {needle: [] for needle in needles}
    for store_id, text in messages(conn):
        for needle in matched(text):
            ids[needle].append(store_id)
    return {query: ids[needle] for needle, aliases in needles.items() for query in aliases}


def draw_queries(conn):
    real = list(historical(conn))
    counts = {kind: Counter() for kind in QUOTAS}
    for _, text in messages(conn):
        identifiers, phrases = candidates(text)
        counts["identifier"].update(identifiers)
        counts["quoted"].update(phrases)

    randomizer = random.Random(SEED)
    pools = defaultdict(list)
    for kind, counter in counts.items():
        for query, count in sorted(counter.items()):
            pools[kind, band_of(count)].append(query)
    buckets = [(kind, band) for kind in QUOTAS for band in BANDS]
    for key in buckets:
        randomizer.shuffle(pools[key])
    drawn = defaultdict(list)
    targets = literal_targets(conn, dict(real))
    while True:
        picked = {}
        for kind, band in buckets:
            pool = pools[kind, band]
            remaining = QUOTAS[kind] - len(drawn[kind, band])
            for _ in range(min(remaining, len(pool))):
                picked[pool.pop()] = kind
        if not picked:
            break
        measured = literal_targets(conn, picked.keys() - targets.keys())
        for query, kind in picked.items():
            ids = targets[query] if query in targets else measured[query]
            band = band_of(len(ids))
            if band != "0" and len(drawn[kind, band]) < QUOTAS[kind]:
                drawn[kind, band].append(query)
                targets[query] = ids

    entries = [("R", query, kind) for query, kind in real]
    entries.extend(("D", query, kind) for kind, band in buckets for query in drawn[kind, band])
    public, private = [], []
    for index, (group, query, kind) in enumerate(entries, 1):
        ids = targets[query]
        public.append({"index": index, "set": group, "hash": sha256(query.encode()).hexdigest(),
                       "kind": kind, "band": band_of(len(ids)), "target_count": len(ids)})
        private.append({"index": index, "query": query, "targets": ids})
    return public, private
