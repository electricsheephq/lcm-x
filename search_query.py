"""Helpers for search query handling across FTS and LIKE fallback paths."""

from __future__ import annotations

import re
import unicodedata
from typing import Callable, List

# Each term is a nested SQL expression: SQLite refuses a query with about 1,000 of them.
LIKE_TERM_LIMIT = 256

_CJK_RE = re.compile(
    r"["
    r"\u3400-\u4dbf"
    r"\u4e00-\u9fff"
    r"\u3000-\u303f"
    r"\u3040-\u30ff"
    r"\uac00-\ud7af"
    r"\uff00-\uffef"
    r"]"
)
_EMOJI_RE = re.compile(
    r"["
    r"\u2600-\u27bf"
    r"\U0001F300-\U0001FAFF"
    r"]"
)
_CYRILLIC_WORD_RE = re.compile(
    r"["
    r"\u02bc"  # the Ukrainian apostrophe
    r"\u0300-\u036f"  # a stress mark, or a letter in two parts
    r"\u0400-\u052f"
    r"]+"
)
# Arabic, Thai, Korean, Japanese and Chinese. Thai, Japanese and Chinese have no spaces between words, Arabic and
# Korean write small words together with the next or last one, so the word index misses most of their questions.
# The ranges are used inside regular expressions here and inside the GLOB that chooses the trigram index's rows.
# One range a line: Hermes' plugin scanner takes a chain of escapes in one string for hidden code.
_ARABIC_RANGES = (
    "\u0600-\u06ff"
    "\u0750-\u077f"
    "\u08a0-\u08ff"
    "\ufb50-\ufdff"
    "\ufe70-\ufefc"
)
_PAIR_RANGES = (
    "\u3005"  # the sign that repeats a character
    "\u3040-\u30ff"
    "\u3400-\u4dbf"
    "\u4e00-\u9fff"
    "\uac00-\ud7a3"
)
TRIGRAM_SCRIPT_RANGES = _ARABIC_RANGES + _PAIR_RANGES + (
    "\u0e00-\u0e7f"  # Thai
    "\u1100-\u11ff"  # Hangul in parts
    "\u3130-\u318f"
    "\u31f0-\u31ff"  # small and half-width katakana
    "\uff66-\uff9f"
    "\uf900-\ufaff"  # rare Chinese characters
    "\U00020000-\U0003ffff"
)
TRIGRAM_SCRIPT_RE = re.compile(f"[{TRIGRAM_SCRIPT_RANGES}]")
# Two characters are a word in Chinese, Japanese and Korean. Two hiragana are nearly always an ending.
_PAIR_RE = re.compile("(?![\u3040-\u309f]{2})" f"(?=([{_PAIR_RANGES}]{{2}}))")
_SPACED_WORD_RE = re.compile(f"[A-Za-z0-9{_ARABIC_RANGES}]+")
SPACED_WORD_END = rf"(?![A-Za-z0-9]|(?=\w)[{_ARABIC_RANGES}])"  # no such letter or digit follows
_QUOTED_PHRASE_RE = re.compile(r'"([^"]+)"')
_ACCENTS = "\u0300-\u036f"  # that stand after their letter, such as the stress in a Russian name
_POSSESSIVE_RE = re.compile(rf"(?<![\w{_ACCENTS}])([\w{_ACCENTS}]+)['\u2019]([sS])(?!\w)")
# In "it's" the s stands for a word, so it stays one. "IT's" is a department.
_CONTRACTED = frozenset((
    "it that what who where when why how there here he she let something nothing anything everything "
    "somebody nobody anybody everybody someone anyone everyone").split())
_BOOLEAN_OPERATORS = {"AND", "OR", "NOT", "NEAR"}
_ASCII_CASE_FOLD = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
_RECALL_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "had", "has", "have", "how", "i", "in", "is", "it", "me",
    "my", "of", "on", "or", "that", "the", "to", "was", "were", "what",
    "when", "where", "which", "who", "why", "with", "you", "your",
    # contraction tails: the tokenizer splits "Alice's" and "don't" at the apostrophe
    "d", "ll", "m", "re", "s", "t", "ve",
})
_RISKY_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9][\-:/][A-Za-z0-9]")
_SPLIT_PUNCT_RE = re.compile(r"[-:/]+")
_STRIP_EDGE_PUNCT = "\"'()[]{}.,;"
# Characters that are special in FTS5 QUERY SYNTAX (as opposed to characters
# FTS5 simply cannot spell in a bareword). Only these have to go on the LIKE
# path, which has no query grammar of its own.
_FTS5_SPECIAL_CHARS = frozenset('"()*^-:{}.')


def _like_safe_char(char: str) -> str:
    """Map one unquoted character to its LIKE-safe form.

    LIKE is a substring match, so the only thing it needs removed is the
    operator punctuation a user typed FOR the index (quoted phrases, prefix
    ``*``). Everything else is signal it can match on — emoji above all, which
    the FTS term form must drop because unicode61 does not index it, and which
    LIKE is therefore the ONLY way to find.
    """
    return " " if char in _FTS5_SPECIAL_CHARS else char


def _fts5_safe_char(char: str) -> str:
    """Map one unquoted character to its FTS5 bareword-safe form.

    An FTS5 bareword accepts only alphanumerics; every other character is
    either query syntax (``"()*^-:{}.``), a string delimiter (``'``), or a
    plain syntax error (``? , & $ ! % = < ;`` ...). A raw natural-language
    question therefore fails ``MATCH`` outright and used to fall through to the
    LIKE full-scan, which blows the recall deadline at scale and returns
    nothing (F31 §3). Substituting a separator instead lets a question reach
    the index in its term form; the default unicode61 tokenizer splits the
    INDEXED text on exactly the same boundary, so no term is lost by the
    substitution.

    ``str.isalnum()`` alone is NOT that boundary: a combining mark is not
    alphanumeric, so a decomposed ``naïve`` (``nai`` + U+0308) split into
    ``nai ve`` while unicode61 indexes the word as ``naive`` — zero rows where
    the raw query matched. Marks therefore stay inside the token, and
    ``sanitize_fts5_query`` composes the query first.
    """
    if char.isalnum() or char.isspace():
        return char
    return char if unicodedata.category(char).startswith("M") else " "


def _lower_operator_tokens(text: str) -> str:
    return " ".join(
        token.lower() if token in _BOOLEAN_OPERATORS else token
        for token in text.split(" ")
    )


def _neutralize_bare_operators(sanitized: str) -> str:
    """Lowercase bare AND/OR/NOT/NEAR outside quoted phrases.

    FTS5 operators are only operators in UPPERCASE, so lowercasing turns them
    back into ordinary barewords. Without this a raw question SILENTLY ACQUIRES
    boolean semantics it never asked for: ``Portland, OR hotel`` sanitized to
    ``Portland OR hotel`` and broadened to a disjunction, while a leading
    ``NOT ready`` was a syntax error that dumped the query onto the LIKE
    full-scan. Raw and deliberate queries share one unmarked entry point, so the
    raw reading has to be the safe one. Quoted phrases are left alone: an
    explicit ``"NEAR"`` is already a literal, not an operator.
    """
    out: list[str] = []
    last = 0
    for match in _QUOTED_PHRASE_RE.finditer(sanitized):
        out.append(_lower_operator_tokens(sanitized[last:match.start()]))
        out.append(match.group(0))
        last = match.end()
    out.append(_lower_operator_tokens(sanitized[last:]))
    return "".join(out)


def _without_s(match: re.Match[str]) -> str:
    word, s = match.groups()
    return match[0] if word.lower() in _CONTRACTED and not (word.isupper() and s == "s") else word


def sanitize_fts5_query(query: str, *, allow_operators: bool = False,
                        agent_operators: bool = False) -> str:
    """Reduce a query to FTS5-safe terms, preserving balanced phrase quotes.

    Composed (NFC) first so a decomposed accent is one alphanumeric character
    rather than a base plus a combining mark, which is what unicode61 folds and
    indexes. The LIKE path deliberately does NOT normalize: it is a literal
    substring match against stored bytes, so it must not re-spell the query.

    ``allow_operators`` is the explicit marker for a query a CALLER composed as
    FTS5 syntax (the benchmark harness joins its barewords with ``OR``). It
    keeps bare AND/OR/NOT/NEAR intact. It must never be set for text that came
    from a user or an agent: the default assumes raw prose, which is the only
    safe reading when the two cannot be told apart.

    ``agent_operators`` is a separate grep-only mode for infix OR/NOT
    and term* prefixes. Other callers retain the existing defaults.
    """
    composed = unicodedata.normalize("NFC", query or "")
    if agent_operators:
        # The index splits "Kit's" into two words. As a word to be found, the "s" would leave out every message that
        # says just "Kit", and match any "it's". A quoted phrase stays as typed.
        composed = "".join(part if i % 2 else _POSSESSIVE_RE.sub(_without_s, part)
                           for i, part in enumerate(re.split(r'("[^"]*")', composed)))
    sanitized = _sanitize_query(composed, _fts5_safe_char)
    if agent_operators:
        return _sanitize_agent_fts5_query(composed, sanitized)
    return sanitized if allow_operators else _neutralize_bare_operators(sanitized)


def _sanitize_agent_fts5_query(query: str, neutral: str) -> str:
    """Grep-only infix operators and term prefixes; malformed quotes stay prose."""
    outside_phrases = _QUOTED_PHRASE_RE.sub(" ", query)
    if query.count('"') % 2 or "(" in outside_phrases or ")" in outside_phrases:
        return _neutralize_bare_operators(neutral)
    safe = _sanitize_query(query, lambda char: char if char == "*" else _fts5_safe_char(char))
    tokens: list[str] = []
    for token in re.findall(r'"[^"]*"|[^\s"]+', safe):
        if token.startswith('"'):
            tokens.append(token)
        elif token.endswith("*") and token.count("*") == 1 and sum(c.isalnum() for c in token[:-1]) >= 2:
            stem = token[:-1]
            tokens.append((stem.lower() if stem in _BOOLEAN_OPERATORS else stem) + "*")
        else:
            tokens.extend(token.replace("*", " ").split())
    operators = {"OR", "NOT"}
    sanitized = " ".join(
        token.lower() if token in {"AND", "NEAR"} else token
        for i, token in enumerate(tokens)
        if token not in operators or (
            0 < i < len(tokens) - 1
            and tokens[i - 1] not in operators and tokens[i + 1] not in operators
        )
    )
    return sanitized or _neutralize_bare_operators(neutral)


def agent_grep_operands(query: str) -> tuple[str, list[str], list[str]]:
    """The grep query as agent FTS5 syntax: (sanitized, tokens, operands). One parse for the message any-term retry
    and for saved-output matching (#2586). An operand is a quoted phrase or a bare term; operators are not operands."""
    safe = sanitize_fts5_query(query, agent_operators=True)
    tokens = re.findall(r'"[^"]*"|[^\s"]+', safe)
    operands = list(dict.fromkeys(token for token in tokens
                                  if token.startswith('"') or token.upper() not in _BOOLEAN_OPERATORS))
    return safe, tokens, operands


def is_fts5_syntax_error(exc: Exception) -> bool:
    """Distinguish MATCH grammar failures from a missing/broken index."""
    return any(marker in str(exc).lower() for marker in (
        "fts5: syntax error", "unterminated string", "malformed match", "fts5: parser stack overflow",
    ))


def sanitize_like_query(query: str) -> str:
    """Strip FTS5 syntax operators, preserving every other character.

    The LIKE path's sanitization has to be WEAKER than the FTS one: a character
    the index cannot spell is still a character LIKE can match. Sharing the FTS
    term form here dropped emoji from the fallback that exists to find them
    (``launch 🚀`` searched only ``%launch%``).
    """
    return _sanitize_query(query, _like_safe_char)


def _sanitize_query(query: str, replace: Callable[[str], str]) -> str:
    """Walk ``query`` outside balanced phrase quotes, mapping chars via ``replace``."""
    if not query:
        return ""

    result: list[str] = []
    quote_buffer: list[str] = []
    in_quote = False
    for char in query:
        if char == '"':
            if in_quote:
                result.append('"')
                result.extend(quote_buffer)
                result.append('"')
                quote_buffer = []
                in_quote = False
            else:
                if result and not result[-1].isspace():
                    result.append(" ")
                in_quote = True
                quote_buffer = []
            continue
        if in_quote:
            quote_buffer.append(char)
            continue
        result.append(replace(char))
    if in_quote and quote_buffer:
        result.extend(replace(char) for char in "".join(quote_buffer))
    return " ".join("".join(result).split())


_WORD_RE = re.compile(r"[\w-]+", re.UNICODE)


def contains_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text or ""))


def contains_emoji(text: str) -> bool:
    return bool(_EMOJI_RE.search(text or ""))


def contains_risky_fts_ascii(text: str) -> bool:
    raw = (text or "").strip()
    if not raw:
        return False
    if raw.count('"') % 2:
        return True
    text_without_phrases = _QUOTED_PHRASE_RE.sub(" ", raw)
    return bool(_RISKY_FTS_TOKEN_RE.search(text_without_phrases))


def requires_like_fallback(query: str, sanitized: str | None = None) -> bool:
    """Whether ``query`` must be answered by the LIKE scan instead of the index.

    The test is what SANITIZATION LOSES, not what the FTS5 query grammar cannot
    spell. A compound token (``art-related``, ``api:v2``, ``a/b``) sanitizes to
    ordinary terms the index answers perfectly well, so routing it to the
    full-table LIKE scan just re-imports the scaling ceiling this branch is
    fixing — 6 of the 50 fixed Phase 1B questions carry a hyphen. The risky-ASCII
    check therefore runs against the SANITIZED form, which is what actually
    reaches ``MATCH``.

    Genuine losses stay on LIKE: unicode61 does not segment CJK, it drops emoji
    from the index entirely, and a query that sanitizes to nothing has no terms
    left to match. Those two character classes are tested against the RAW query
    because sanitization is exactly what removes them.
    """
    raw = query or ""
    safe = sanitize_fts5_query(raw) if sanitized is None else (sanitized or "")
    if not safe.strip():
        return True
    if contains_cjk(raw) or contains_emoji(raw):
        return True
    return contains_risky_fts_ascii(safe)


def _token_variants(token: str) -> List[str]:
    cleaned = (token or "").strip().strip(_STRIP_EDGE_PUNCT)
    if not cleaned:
        return []
    if cleaned.upper() in _BOOLEAN_OPERATORS:
        return []

    variants = [cleaned]
    if _SPLIT_PUNCT_RE.search(cleaned):
        parts = [part for part in _SPLIT_PUNCT_RE.split(cleaned) if part]
        if len(parts) > 1:
            variants.extend(parts)

    deduped: list[str] = []
    seen: set[str] = set()
    for variant in variants:
        if variant not in seen:
            deduped.append(variant)
            seen.add(variant)
    return deduped


def extract_search_terms(query: str) -> List[str]:
    text = (query or "").strip()
    if not text:
        return []

    terms: list[str] = []
    for phrase in _QUOTED_PHRASE_RE.findall(text):
        cleaned = phrase.strip()
        if cleaned:
            terms.append(cleaned)

    text_without_phrases = _QUOTED_PHRASE_RE.sub(" ", text)
    for token in text_without_phrases.split():
        terms.extend(_token_variants(token))

    if not terms:
        fallback_text = text.strip().strip(_STRIP_EDGE_PUNCT)
        if fallback_text:
            terms.append(fallback_text)

    deduped: list[str] = []
    seen: set[str] = set()
    for term in terms:
        if term not in seen:
            deduped.append(term)
            seen.add(term)
    return deduped


def extract_quoted_phrases(query: str) -> List[str]:
    return [phrase.strip() for phrase in _QUOTED_PHRASE_RE.findall(query or "") if phrase.strip()]


def limit_like_terms(terms: list[str]) -> tuple[list[str], int]:
    """Keep the longest terms, in their order, and say how many were left out."""
    skipped = len(terms) - LIKE_TERM_LIMIT
    if skipped <= 0:
        return terms, 0
    # Stable sorting gives earlier terms priority when lengths tie.
    longest = sorted(range(len(terms)), key=lambda index: len(terms[index]), reverse=True)
    return [terms[index] for index in sorted(longest[:LIKE_TERM_LIMIT])], skipped


def recall_content_terms(query: str) -> list[str]:
    """Return recall's FTS5-ready content terms, including quoted literals/phrases.

    Each term is split on the same boundary the sanitizer uses, which is the boundary unicode61 indexes on, so
    ``Alice's`` searches ``Alice`` and ``3.14`` searches ``3`` and ``14``; deleting the punctuation would search
    tokens the index never holds. A phrase the query quoted stays one quoted phrase. An exact ``NOT`` or ``NEAR``
    is quoted so it stays a term, never an operator. Case is left to the tokenizer: Python's case mapping is
    newer than unicode61's and would change what matches.
    """
    composed = unicodedata.normalize("NFC", query or "")
    quoted = set(extract_quoted_phrases(composed))
    parts: list[str] = []
    terms = extract_search_terms(composed)
    terms.extend(token for token in _QUOTED_PHRASE_RE.sub(" ", composed).split() if token in {"NOT", "NEAR"})
    for term in terms:
        tokens = "".join(_fts5_safe_char(char) for char in term).split()
        if term in quoted:
            if tokens:
                parts.append('"' + " ".join(tokens) + '"')
            continue
        for token in tokens:
            if token.translate(_ASCII_CASE_FOLD) in _RECALL_STOPWORDS:
                continue
            parts.append(f'"{token}"' if token in _BOOLEAN_OPERATORS else token)
    # Keep the first spelling; Python's Unicode case mapping is newer than unicode61's.
    unique: dict[str, str] = {}
    for part in parts:
        unique.setdefault(part.translate(_ASCII_CASE_FOLD), part)
    return list(unique.values())


def build_recall_or_query(query: str) -> str:
    """Compose recall's content terms as one FTS5 OR expression."""
    return " OR ".join(recall_content_terms(query))


def widen_cyrillic_terms(match: str) -> str:
    """Let a sanitized OR query also find the other forms of its Cyrillic words.

    The stem index cuts English endings only, so ``серверами`` missed ``сервер``. The beginning of each Cyrillic
    word of five letters or more joins as a prefix: ``серверами OR сервер*``. Such a word then counts twice, so every
    other word is asked twice too; otherwise a name like ``Олег`` or ``Kubernetes`` would drown among the longer
    words beside it. A query with another operator than OR stays as it is, and so does a pasted text of more than 16
    words: it has words enough, and twice as many take too long in a big store.
    """
    tokens = re.findall(r'"[^"]*"|[^\s"]+', match)
    words = tokens[::2]
    if len(words) > 16 or any(operator != "OR" for operator in tokens[1::2]):
        return match
    again = [word[:max(min(5, len(word) - 1), len(word) - 2 - len(word) // 6)] + "*"
             if len(word) > 4 and _CYRILLIC_WORD_RE.fullmatch(word) else word for word in words]
    return " OR ".join([match, *again]) if again != words else match


def trigram_terms(match: str) -> tuple[list[str], list[str], list[str]]:
    """Split recall's OR query for the trigram index: (pieces, pairs, words). Three empty lists: not a question for it.

    A run of Arabic, Thai, Korean, Japanese or Chinese becomes its overlapping pieces of three characters. ``pairs``
    are its overlapping words of two characters and every term of up to two, which that index can only look up as
    the beginning of a piece. What another script spells stays whole, as a piece and in ``words``, the part for the
    word index. More terms than the character scan takes go there, which says how many it leaves out.
    """
    terms = [term for term in re.findall(r'"[^"]*"|[^\s"]+', match) if term != "OR"]
    if len(terms) > LIKE_TERM_LIMIT or not TRIGRAM_SCRIPT_RE.search(match):
        return [], [], []
    pieces: list[str] = []
    pairs: list[str] = []
    words: list[str] = []
    for term in terms:
        text = term.strip('"')
        native = TRIGRAM_SCRIPT_RE.search(text)
        # A quoted phrase of whole words is asked of the word index too, which minds no comma or line break in it.
        spaced = not native or text != term and all(map(is_spaced_word, text.split()))
        if spaced and not requires_like_fallback(text, f'"{text}"'):
            words.append(f'"{text}"' if text != term or text in _BOOLEAN_OPERATORS else text)
        if len(text) < 3:
            pairs.append(text)
        elif not native or text != term:
            pieces.append(text)
        else:
            pieces.extend(text[i:i + 3] for i in range(len(text) - 2))
            pairs.extend(_PAIR_RE.findall(text))
            words.extend(re.findall(r"[A-Za-z][A-Za-z0-9]+", text))
    pieces = list(dict.fromkeys(pieces))
    if len(pieces) > 48:
        # Reserve places for words the user separated, not pairs cut out of a long passage.
        pairs = [text for term in terms if len(text := term.strip('"')) < 3]
        if len(pairs) > 48:
            return [], [], []
    return pieces, list(dict.fromkeys(pairs)), list(dict.fromkeys(words))


def is_spaced_word(text: str) -> bool:
    """Whether the script of this word sets spaces between words, so that a letter behind it makes it another word."""
    if not text.isalnum():
        text = "".join(c for c in text if not unicodedata.category(c).startswith("M"))
    return text.isalnum() and bool(_SPACED_WORD_RE.fullmatch(text))


def is_identifier_shaped_query(query: str) -> bool:
    """Recognize unquoted compound identifiers without changing prose/LIKE routes."""
    if not query or '"' in query or any(char.isspace() for char in query):
        return False
    if "_" not in query and not any(char.isdigit() for char in query):
        return False
    safe = sanitize_fts5_query(query)
    return not requires_like_fallback(query, safe) and len(safe.split()) >= 2


def escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def count_term_matches(text: str, term: str) -> int:
    haystack = (text or "")
    needle = (term or "")
    if not haystack or not needle:
        return 0
    return haystack.lower().count(needle.lower())


def compute_directness_score(text: str, terms: List[str], phrases: List[str] | None = None) -> float:
    content = text or ""
    if not content:
        return 0.0

    unique_hits = 0
    total_hits = 0
    non_phrase_unique_hits = 0
    non_phrase_total_hits = 0
    normalized_phrases = {(phrase or "").strip().lower() for phrase in (phrases or []) if (phrase or "").strip()}
    for term in terms:
        matches = count_term_matches(content, term)
        if matches > 0:
            unique_hits += 1
            total_hits += matches
            if term.strip().lower() not in normalized_phrases:
                non_phrase_unique_hits += 1
                non_phrase_total_hits += matches

    phrase_hits = 0
    lowered = content.lower()
    for phrase in phrases or []:
        if phrase and phrase.lower() in lowered:
            phrase_hits += 1

    repetition_penalty = max(0, total_hits - unique_hits)
    non_phrase_repetition_penalty = max(0, non_phrase_total_hits - non_phrase_unique_hits)
    score = float((unique_hits * 5) + (phrase_hits * 8))
    if not phrases:
        score -= min(repetition_penalty, 6)
    else:
        score -= min(non_phrase_repetition_penalty, 6)

    if phrases:
        for phrase in phrases:
            normalized_phrase = (phrase or "").strip().lower()
            if not normalized_phrase:
                continue
            phrase_occurrences = lowered.count(normalized_phrase)
            if phrase_occurrences <= 1:
                continue
            segments = re.split(re.escape(normalized_phrase), lowered)
            gap_unique_counts = []
            for segment in segments:
                segment_tokens = [
                    token.lower()
                    for token in _WORD_RE.findall(segment)
                    if any(char.isalpha() for char in token)
                ]
                gap_unique_counts.append(len(set(segment_tokens)))
            interior_gap_counts = gap_unique_counts[1:-1]
            tail_gap_count = gap_unique_counts[-1] if gap_unique_counts else 0
            extra_occurrences = phrase_occurrences - 1
            score -= extra_occurrences * 0.5
            score -= sum(1.5 for count in interior_gap_counts if 0 < count <= 4)
            if all(count == 0 for count in interior_gap_counts) and tail_gap_count <= 2:
                score -= min(extra_occurrences, 3) * 1.0

    return score


def _is_precise_query_shape(terms: List[str], phrases: List[str] | None = None) -> bool:
    if len(terms) == 1:
        return True
    return len(phrases or []) == 1 and len(terms) <= 2


def should_widen_candidate_fetch(terms: List[str], phrases: List[str] | None = None) -> bool:
    return _is_precise_query_shape(terms, phrases)


def should_apply_directness_rank_adjustment(terms: List[str], phrases: List[str] | None = None) -> bool:
    return _is_precise_query_shape(terms, phrases)


def compute_directness_rank_bonus_upper_bound(terms: List[str], phrases: List[str] | None = None) -> float:
    return float((len(terms) * 5) + (len(phrases or []) * 8))


def compute_search_fetch_limit(limit: int, terms: List[str], phrases: List[str] | None = None) -> int:
    base = max(limit * 5, limit, 20)
    if should_widen_candidate_fetch(terms, phrases):
        return max(base, limit * 10, 50)
    return base


def compute_like_fallback_fetch_limit(limit: int, terms: List[str], phrases: List[str] | None = None) -> int:
    """Bound LIKE fallback candidate rows before Python-side scoring/sorting."""
    return compute_search_fetch_limit(limit, terms, phrases)


def compute_search_candidate_cap(limit: int) -> int:
    """Return a hard upper bound on candidate rows inspected per search call."""
    return min(max(limit * 20, limit, 500), 5_000)


AGE_DECAY_RATE = 0.001


def normalize_search_sort(sort: str | None) -> str:
    """Normalize sort parameter to one of: recency, relevance, hybrid."""
    normalized = (sort or "recency").strip().lower()
    return normalized if normalized in {"recency", "relevance", "hybrid"} else "recency"


def build_snippet_with_span(text: str, terms: List[str], width: int = 80) -> tuple[str, int, int]:
    """Return the legacy preview and its undecorated source span."""
    content = (text or "")
    if not content:
        return "", 0, 0
    lowered = content.lower()
    for term in terms:
        if not term:
            continue
        idx = lowered.find(term.lower())
        if idx >= 0:
            match_start, match_end = idx, idx + len(term)
            if len(lowered) != len(content):
                lowered_end = idx + len(term.lower())
                lowered_pos = 0
                for source_pos, ch in enumerate(content):
                    next_pos = lowered_pos + len(ch.lower())
                    if lowered_pos <= idx < next_pos:
                        match_start = source_pos
                    if next_pos >= lowered_end:
                        match_end = source_pos + 1
                        break
                    lowered_pos = next_pos
            start = max(0, match_start - width // 2)
            end = min(len(content), match_end + width // 2)
            snippet = content[start:end]
            if start > 0:
                snippet = "..." + snippet
            if end < len(content):
                snippet = snippet + "..."
            return snippet, start, end
    return content[:width] + ("..." if len(content) > width else ""), 0, min(len(content), width)
