"""#2924: the restart walk's window search, restricted to starts aligned on the last tool anchor,
answers exactly as the full scan over every start does."""

import random

from hermes_lcm.reconcile import (
    _contains_anchored_identity_window,
    _contains_identity_window,
    _identity_window_positions,
)


def _ident(rng, ids, contents):
    role = rng.choice(["tool", "tool", "assistant", "user"])
    call_id = rng.choice(ids) if role == "tool" else rng.choice(["", "", rng.choice(ids)])
    return (role, rng.choice(contents), call_id, rng.choice(["", "[c]"]), "t" if role == "tool" else "")


def _cases(seed, count):
    rng = random.Random(seed)
    for _ in range(count):
        ids = [f"call_{i}" for i in range(rng.randint(1, 4))] + [""]
        contents = ["a", "b", "c"][: rng.randint(1, 3)]
        hay = [_ident(rng, ids, contents) for _ in range(rng.randint(0, 24))]
        if hay and rng.random() < 0.7:
            # Plant a real window (the edges included) so matches are common, not just misses.
            start = rng.randint(0, len(hay) - 1)
            needle = list(hay[start : start + rng.randint(1, len(hay) - start)])
        else:
            needle = [_ident(rng, ids, contents) for _ in range(rng.randint(1, 26))]
        if rng.random() < 0.3 and needle:
            index = rng.randrange(len(needle))
            needle[index] = _ident(rng, ids, contents)
        literal = None
        roll = rng.random()
        if roll < 0.25:
            literal = list(needle)
        elif roll < 0.75:
            literal = [
                (row[0], row[1] + " [literal]", *row[2:]) if rng.random() < 0.3 else row for row in needle
            ]
            if rng.random() < 0.3 and hay:
                literal[rng.randrange(len(literal))] = rng.choice(hay)
        anchors = [i for i, row in enumerate(needle) if row[0] == "tool" and row[2]]
        if anchors:
            yield hay, needle, literal, anchors[-1]


def test_anchored_window_equals_full_scan_on_random_cases():
    checked = matched = 0
    for hay, needle, literal, anchor in _cases(2924, 40000):
        expected = _contains_identity_window(hay, needle, literal)
        assert _contains_anchored_identity_window(
            hay, needle, literal, anchor, _identity_window_positions(hay),
        ) == expected, (hay, needle, literal, anchor)
        checked += 1
        matched += expected
    # Exercise both answers, many times each.
    assert checked > 10000 and 1000 < matched < checked - 1000


def test_anchored_window_with_a_recurring_anchor_id():
    """Up to 69 stored rows share one call id on a real store (#2975): every aligned start is tried."""
    anchor_row = ("tool", "same", "call_x", "", "t")
    hay = []
    for i in range(69):
        hay += [("assistant", f"a{i}", "", "[c]", ""), anchor_row]
    needle = [("assistant", "a68", "", "[c]", ""), anchor_row]
    positions = _identity_window_positions(hay)
    assert _contains_anchored_identity_window(hay, needle, None, 1, positions) is True
    assert _contains_identity_window(hay, needle, None) is True
    miss = [("assistant", "zz", "", "[c]", ""), anchor_row]
    assert _contains_anchored_identity_window(hay, miss, None, 1, positions) is False
    assert _contains_anchored_identity_window(hay, miss, [("assistant", "a3", "", "[c]", ""), anchor_row], 1, positions)


def test_anchored_window_falls_back_on_a_mismatched_literal_length():
    hay = [("assistant", "x", "", "", ""), ("tool", "r", "call_a", "", "t")]
    needle = [("tool", "r", "call_a", "", "t")]
    literal = [("tool", "r", "call_a", "", "t"), ("user", "u", "", "", "")]
    assert _contains_anchored_identity_window(
        hay, needle, literal, 0, _identity_window_positions(hay),
    ) == _contains_identity_window(hay, needle, literal)
