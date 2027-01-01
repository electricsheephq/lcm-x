"""Shared summariser input budget (#611 / #440), including externalised previews."""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional

from .tokens import count_tokens

CLIP_MARKER = "\n...[truncated]...\n"


def externalized_preview(content: str) -> str:
    """Budgeted text appended after, never inside, an externalised placeholder."""
    if not content:
        return ""
    if len(content) <= 900:
        return f"\n[preview: {content}]"
    return f"\n[preview: {content[:600]} … {content[-300:]}]"


def share_previews(previews: Dict[int, Optional[str]], keys: Iterable[int], room: int) -> Dict[int, Optional[str]]:
    """If the previews under *keys* don't fit into the room together, shorten those over an equal share of it.
    Each keeps its start and its end, down to about 100 characters."""
    sizes = sorted((count_tokens(previews[key]), at, key) for at, key in enumerate(keys) if previews.get(key))
    if sum(size for size, _, _ in sizes) <= room:
        return previews
    out = dict(previews)
    for place, (size, _, key) in enumerate(sizes):
        share, text = room // (len(sizes) - place), previews[key]
        keep = len(text)
        while size > share and keep > 110:
            keep = keep * 9 // 10
            out[key] = f"{text[:keep - keep // 3]} … {text[-(keep // 3):]}"
            size = count_tokens(out[key])
        room -= size
    return out


def clip_to_budget(texts: List[str], budget_tokens: int, kinds: Optional[List[str]] = None, *, preview_room=None, read_preview=None, share=True) -> List[str]:
    """Keep legacy floors and cap whole saved previews separately.

    ``kinds`` distinguishes message contents, arguments and externalized previews.
    Labels, placeholders and share clip markers sit outside the text budget.
    """
    if kinds and "saved_preview" in kinds:
        other = [(text, kind) for text, kind in zip(texts, kinds) if kind != "saved_preview"]
        regular = iter(clip_to_budget([text for text, _ in other], budget_tokens, [kind for _, kind in other]))
        out = [text if kind == "saved_preview" else next(regular) for text, kind in zip(texts, kinds)]
        # Labels and placeholders sit outside the text limit, so a chunk of many large results needs its own cap.
        # An eighth holds every preview of a chunk the turn builds from full results (900 of 12,000+ characters each).
        left = budget_tokens // 8
        if preview_room is not None and not (left := preview_room(out, left)):
            return out  # the turn's slots are still empty
        slots = [index for index in reversed(range(len(kinds))) if kinds[index] == "saved_preview"]
        previews = {index: out[index] if read_preview is None else read_preview(index) for index in slots}
        if share and read_preview is not None:  # in the turn; the worker has shared its room before
            previews = share_previews(previews, slots, left)
        for index, preview in previews.items():
            fits = (size := count_tokens(preview)) <= left
            if not (fits or share):
                break  # a larger try that falls back takes the newest, up to the first that doesn't fit; the others are empty
            left -= size * fits
            out[index] = preview if fits else ""
        return out
    # Messages and arguments keep at least as many characters as v0.26.0;
    # previews have no legacy floor. Text tokens are bounded by the legacy
    # total plus leaf_chunk_tokens (2% token-share allowance).
    # #899: a single proportional clip targets leaf_chunk_tokens, outside the #722
    # verbatim window while leaf_chunk_tokens > 2 * l3_truncate_tokens
    # (defaults: 20,000 > 1,024; fleet: 8,000 > 1,024).
    counts = [count_tokens(text) if text else 0 for text in texts]
    total, budget = sum(counts), max(1, int(budget_tokens))
    if total <= budget:
        return list(texts)
    out = []
    for index, (text, tokens) in enumerate(zip(texts, counts)):
        kind = kinds[index] if kinds is not None else "message"
        if kind == "preview":
            floor, floor_chars = "", 0
        elif len(text) <= (500 if kind == "arguments" else 3_000):
            floor, floor_chars = text, len(text)
        elif kind == "arguments":
            floor, floor_chars = text[:400] + "...", 400
        else:
            floor, floor_chars = text[:2_000] + CLIP_MARKER + text[-800:], 2_800
        keep = len(text) * budget // total if tokens else 0
        if kind == "preview" and keep < 200:
            out.append("")
            continue
        if keep <= floor_chars:
            out.append(floor)
            continue
        if keep >= len(text):
            out.append(text)
            continue
        head = keep * 5 // 7
        tail = keep - head
        share = (tokens * budget + total - 1) // total
        target = share * 102 // 100
        if count_tokens(text[:head] + (text[-tail:] if tail else "")) > target:
            floor_text = floor if kind in ("arguments", "preview") else text[:2_000] + text[-800:]
            if count_tokens(floor_text) > target:
                out.append(floor)
                continue
            low, high = floor_chars, keep
            while high - low > 1:
                keep = (low + high) // 2
                head = keep * 5 // 7
                tail = keep - head
                if count_tokens(text[:head] + (text[-tail:] if tail else "")) <= target:
                    low = keep
                else:
                    high = keep
            if low == floor_chars or (kind == "preview" and low < 200):
                out.append(floor)
                continue
            head = low * 5 // 7
            tail = low - head
        out.append(text[:head] + CLIP_MARKER + (text[-tail:] if tail else ""))
    return out
