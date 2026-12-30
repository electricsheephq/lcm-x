"""Draw the fixed, balanced query set and scan literal message targets."""

import json
import random
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
from hmac import digest
from itertools import groupby
from secrets import token_bytes

from hermes_lcm.message_analysis import _tool_call_id
from hermes_lcm.message_content import canonical_value
from hermes_lcm.search_query import (
    _ASCII_CASE_FOLD, build_recall_or_query, contains_emoji, extract_quoted_phrases, extract_search_terms,
    is_identifier_shaped_query, limit_like_terms, requires_like_fallback, sanitize_fts5_query, sanitize_like_query,
)
from hermes_lcm.store import _OWN_TOOL_NAMES

from .read import QUOTAS, SEED
IDENTIFIERS = re.compile(r"\w+(?:[.-]\w+)*")
PHRASE_WORDS = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
LCM_TOOLS = tuple(sorted(_OWN_TOOL_NAMES))  # with the removed ones: old chats hold their answers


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


def stored_calls(calls_json):
    """Return a row's tool calls; like the product's reader, skip a damaged value."""
    try:
        calls = json.loads(calls_json)
    except (ValueError, TypeError):
        return ()
    return calls if isinstance(calls, list) else ()


def historical(conn):
    sql = "SELECT tool_calls FROM messages WHERE tool_calls IS NOT NULL ORDER BY store_id"
    for (calls_json,) in conn.execute(sql):
        for call in stored_calls(calls_json):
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
            if isinstance(query, str) and (kind := kind_of(query := canonical_value(query).strip())):
                yield query, kind


def unnamed_tool_exclusions(conn):
    rows = conn.execute(
        "SELECT session_id, store_id, role, tool_call_id, tool_calls FROM messages "
        "WHERE (role='assistant' AND tool_calls IS NOT NULL) "
        "OR (role='tool' AND COALESCE(tool_name, '')='') ORDER BY session_id, store_id"
    )
    excluded = set()
    unresolved = 0
    for _, session in groupby(rows, lambda row: row[0]):
        latest = {}
        for _, store_id, role, call_id, calls_json in session:
            if role == "assistant":
                calls = stored_calls(calls_json)
                if isinstance(calls, tuple) or not all(map(_tool_call_id, calls)):
                    latest.clear()
                for call in calls:
                    if key := _tool_call_id(call):
                        function = call.get("function", call)
                        latest[key] = function.get("name") if isinstance(function, dict) else None
                continue
            name = latest.get((call_id or "").strip())
            if not name or name in LCM_TOOLS:
                excluded.add(store_id)
                unresolved += not name
    return excluded, unresolved


def messages(conn, excluded):
    marks = ",".join("?" for _ in LCM_TOOLS)
    rows = conn.execute(
        f"SELECT store_id, content FROM messages WHERE content IS NOT NULL "
        f"AND NOT (role='tool' AND COALESCE(tool_name, '') IN ({marks})) ORDER BY store_id", LCM_TOOLS,
    )
    return ((store_id, text) for store_id, text in rows if store_id not in excluded)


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


def matcher(needles):
    prefixes = defaultdict(list)
    for needle in needles:
        prefixes[needle[:8]].append(needle)
    if not prefixes:
        return lambda _: ()
    alternatives = "|".join(map(re.escape, sorted({prefix[:4] for prefix in prefixes})))
    pattern = re.compile(alternatives)
    lengths = sorted({len(prefix) for prefix in prefixes})

    @lru_cache(maxsize=256)
    def matched(text):
        found = set()
        text = text.casefold()
        pos = 0
        while match := pattern.search(text, pos):
            start = match.start()
            for length in lengths:
                for needle in prefixes.get(text[start:start + length], ()):
                    if text.startswith(needle, start):
                        found.add(needle)
            pos = start + 1
        return found

    return matched


def literal_targets(conn, queries, excluded=None):
    if excluded is None:
        excluded, _ = unnamed_tool_exclusions(conn)
    phrases = {query: set(part.casefold() for part in (extract_quoted_phrases(query) or [query]))
               for query in queries}
    match = matcher(set().union(*phrases.values()))
    by_phrase = defaultdict(list)
    for query, parts in phrases.items():
        by_phrase[min(parts)].append(query)
    ids = {query: [] for query in phrases}
    for store_id, text in messages(conn, excluded):
        found = match(text)
        for part in found:
            for query in by_phrase.get(part, ()):
                if phrases[query] <= found:
                    ids[query].append(store_id)
    return ids


def candidate_counts(rows, randomizer):
    sample = []
    for i, (_, text) in enumerate(rows(), 1):
        slot = i - 1 if i <= 4096 else randomizer.randrange(i)
        if i <= 4096:
            sample.append(text)
        elif slot < len(sample):
            sample[slot] = text
    retained = set()
    for text in dict.fromkeys(sample):
        for choices in candidates(text.casefold()):
            retained.update(randomizer.sample(sorted(choices), min(16, len(choices))))
    match = matcher(map(literal, retained))
    return Counter(needle for _, text in rows() for needle in match(text)), retained


def search_key(tokenizer, query, kind):
    expression = f'"{query}"' if kind == "identifier" else (
        "" if contains_emoji(query) else build_recall_or_query(query)
    )
    raw = expression or query
    safe = sanitize_fts5_query(raw, allow_operators=bool(expression))
    if requires_like_fallback(raw, safe):
        return "like", frozenset(term.translate(_ASCII_CASE_FOLD)
                                 for term in limit_like_terms(extract_search_terms(sanitize_like_query(raw)))[0])
    terms = re.findall(r'"[^"]+"|[^\s"]+', safe)
    tokens = set()
    for term in terms:
        if term == "OR":
            continue
        tokenizer.execute("DELETE FROM words")
        tokenizer.execute("INSERT INTO words VALUES (?)", (term,))
        tokens.add(tuple(t for (t,) in tokenizer.execute("SELECT term FROM terms ORDER BY offset")))
    # Only an identifier falls back to an OR search after a clean phrase miss.
    return "fts", kind, frozenset(tokens)


def draw_queries(conn, excluded=None):
    if excluded is None:
        excluded, _ = unnamed_tool_exclusions(conn)
    randomizer = random.Random(SEED)
    counts, retained = candidate_counts(lambda: messages(conn, excluded), randomizer)
    pools = defaultdict(list)
    for query in sorted(retained):
        if count := counts[literal(query)]:
            pools[kind_of(query), band_of(count)].append(query)
    entries = {}
    with closing(sqlite3.connect(":memory:")) as tokenizer:
        tokenizer.execute("CREATE VIRTUAL TABLE words USING fts5(text, tokenize='porter unicode61')")
        tokenizer.execute("CREATE VIRTUAL TABLE terms USING fts5vocab(words, instance)")
        for query, kind in historical(conn):
            key = search_key(tokenizer, query, kind)
            entries.setdefault(key, ("R", kind, Counter()))[2][query] += 1
        for (kind, _), pool in pools.items():
            randomizer.shuffle(pool)
            remaining = QUOTAS[kind]
            for query in pool:
                key = search_key(tokenizer, query, kind)
                if key not in entries:
                    entries[key] = ("D", kind, Counter({query: 1}))
                    remaining -= 1
                    if not remaining:
                        break

    targets = literal_targets(conn, {next(iter(aliases)) for _, _, aliases in entries.values()}, excluded)
    key = token_bytes(32)
    public, private = [], []
    for index, (group, kind, aliases) in enumerate(entries.values(), 1):
        query = next(iter(aliases))
        ids = sorted(targets[query])  # of the spelling that is run
        public.append({"index": index, "set": group, "hash": digest(key, query.encode(), "sha256").hex(),
                       "kind": kind, "band": band_of(len(ids)), "target_count": len(ids),
                       "occurrences": sum(aliases.values())})
        private.append({"index": index, "query": query, "targets": ids})
    return public, private, key.hex()
