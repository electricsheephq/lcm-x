"""Ordered result and error parity for the indexed canonical frontier."""

from __future__ import annotations

import random
from typing import Mapping, Sequence

import pytest

from hermes_lcm.rollup_periods import (
    CanonicalFrontierOverlapError,
    CoverageNode,
    canonical_frontier,
)


def _reference_canonical_frontier(
    nodes: Sequence[CoverageNode],
    *,
    source_lineage: Mapping[int, Sequence[int]] | None = None,
) -> list[CoverageNode]:
    """Return the canonical, order-independent covering set of ``nodes``.

    Every candidate is reduced to its transitive terminal-node lineage. Exact
    lineage duplicates collapse to one deterministic representative (greatest
    depth, then lowest node id), and a proper superset suppresses its subsets.
    Partial overlaps are ambiguous: keeping both double-consumes shared content,
    while dropping either loses unique content, so callers must defer/fail closed.

    Callers whose candidates can omit intermediate nodes supply the bounded
    ``source_lineage`` closure loaded by :func:`load_source_lineage`.
    """
    lineage = {
        int(node_id): tuple(int(source_id) for source_id in source_ids)
        for node_id, source_ids in (source_lineage or {}).items()
    }
    for node in nodes:
        lineage.setdefault(node.node_id, node.source_node_ids)

    leaf_memo: dict[int, frozenset[int]] = {}

    def terminal_lineage(node_id: int, active: set[int]) -> frozenset[int]:
        cached = leaf_memo.get(node_id)
        if cached is not None:
            return cached
        if node_id in active:
            raise CanonicalFrontierOverlapError(
                f"summary lineage cycle reaches node {node_id}"
            )
        source_ids = lineage.get(node_id, ())
        if not source_ids:
            leaves = frozenset((node_id,))
        else:
            active.add(node_id)
            try:
                leaves = frozenset(
                    leaf_id
                    for source_id in source_ids
                    for leaf_id in terminal_lineage(int(source_id), active)
                )
            finally:
                active.remove(node_id)
        leaf_memo[node_id] = leaves
        return leaves

    by_leaf_set: dict[frozenset[int], list[CoverageNode]] = {}
    for node in nodes:
        by_leaf_set.setdefault(terminal_lineage(node.node_id, set()), []).append(node)

    representatives = {
        leaf_set: min(group, key=lambda node: (-node.depth, node.node_id))
        for leaf_set, group in by_leaf_set.items()
    }
    leaf_sets = list(representatives)
    for index, left in enumerate(leaf_sets):
        for right in leaf_sets[index + 1 :]:
            if left & right and not (left <= right or right <= left):
                raise CanonicalFrontierOverlapError(
                    "summary lineages partially overlap without containment"
                )

    maximal = {
        leaf_set
        for leaf_set in leaf_sets
        if not any(leaf_set < other for other in leaf_sets)
    }
    selected_ids = {
        representatives[leaf_set].node_id
        for leaf_set in maximal
    }
    return [node for node in nodes if node.node_id in selected_ids]


def _outcome(reduce_frontier, nodes, source_lineage):
    try:
        return [node.node_id for node in reduce_frontier(nodes, source_lineage=source_lineage)]
    except Exception as exc:
        return type(exc), str(exc)


def _forest(rng, leaves):
    nodes = leaves.copy()
    level = leaves.copy()
    for depth in range(1, rng.randint(2, 5)):
        rng.shuffle(level)
        parents = []
        while len(level) >= 2:
            children = [level.pop() for _ in range(rng.randint(2, min(len(level), 4)))]
            parents.append(CoverageNode(
                len(nodes) + len(parents), depth, tuple(node.node_id for node in children)
            ))
        nodes.extend(parents)
        level = parents
    return nodes


def test_seeded_frontier_matches_reference():
    rng = random.Random(3620)
    for trial in range(100):
        leaves = [CoverageNode(node_id, 0) for node_id in range(rng.randint(12, 36))]
        forest = _forest(rng, leaves)
        root = forest[-1]
        duplicates = [
            CoverageNode(1000, root.depth, (root.node_id,)),
            CoverageNode(1001, root.depth + 1, (root.node_id,)),
            CoverageNode(1002, root.depth + 1, (root.node_id,)),
        ]
        closure = {root.node_id: (1003,), 1003: (1004,), 1004: root.source_node_ids}
        a, b, c, d = rng.sample(range(len(leaves)), 4)
        # Both sets are contained by the same root. Their own overlap must still fail.
        overlap = [
            CoverageNode(1005, 1, (a, b)),
            CoverageNode(1006, 1, (b, c) if trial % 2 else (b, c, d)),
            CoverageNode(1007, 2, (a, b, c, d)),
        ]
        cycle = [CoverageNode(1008, 1, (1009,)), CoverageNode(1009, 2, (1008,))]
        cases = {
            "forest": (forest, None),
            "duplicates": (forest + duplicates, None),
            "closure": (forest, closure),
            "overlap": (leaves + overlap, None),
            # No common superset: the first set seen for each shared leaf is one of the two.
            "overlap-top": (leaves + overlap[:2], None),
            "cycle": (forest + cycle, None),
            "cycle-before-overlap": (leaves + overlap + cycle, None),
            "closure-cycle": (forest, {root.node_id: (1003,), 1003: (root.node_id,)}),
            "leaf-only": (leaves, None),
            "single": ([root], closure),
            "empty": ([], None),
        }
        for shape, (nodes, source_lineage) in cases.items():
            shuffled = nodes.copy()
            rng.shuffle(shuffled)
            for order, candidates in (("original", nodes), ("shuffled", shuffled)):
                expected = _outcome(_reference_canonical_frontier, candidates, source_lineage)
                assert _outcome(canonical_frontier, candidates, source_lineage) == expected, (
                    trial, shape, order
                )


@pytest.mark.parametrize("shape", ["4096-leaves", "nested-tree"])
def test_large_frontier_matches_reference(shape):
    if shape == "4096-leaves":
        nodes = [CoverageNode(node_id, 0) for node_id in reversed(range(4096))]
    else:
        nodes = [CoverageNode(node_id, 0) for node_id in range(1024)]
        level = nodes.copy()
        for depth in range(1, 6):
            parents = [
                CoverageNode(
                    len(nodes) + index // 4,
                    depth,
                    tuple(node.node_id for node in level[index:index + 4]),
                )
                for index in range(0, len(level), 4)
            ]
            nodes.extend(parents)
            level = parents
        random.Random(3620).shuffle(nodes)

    expected = [node.node_id for node in _reference_canonical_frontier(nodes)]
    assert [node.node_id for node in canonical_frontier(nodes)] == expected
