from collections import namedtuple
from types import SimpleNamespace

from bench.instruments.quick_card import overlay

Entry = namedtuple("Entry", "ref is_descriptor")
NewRow = namedtuple("NewRow", "index")
Descriptor = namedtuple("Descriptor", "view_seq output_index")


def test_plan_resolves_only_this_calls_new_rows_and_preserves_descriptor():
    classifier = SimpleNamespace(NewRow=NewRow)
    plan = SimpleNamespace(entries=[
        Entry(Descriptor(4, 0), True), Entry(NewRow(1), False),
        Entry(NewRow(2), False), Entry(38, False),
    ])
    vector = overlay.resolved_entries(
        classifier, plan, {1: 9}, {9: 29, 10: 30},
        [{"view_seq": 4, "output_index": 0, "emission_id": 58}],
    )
    assert vector == (Entry(58, True), Entry(29, False), Entry(None, False), Entry(38, False))
    assert overlay.retained_entry(Entry(None, False), vector[0]) == Entry(58, True)


def test_retention_uses_exact_position_then_unique_digest():
    row = {"role": "user", "content": "same"}
    twin = row.copy()
    unique = row | {"content": "unique"}
    modified = row | {"content": "before"}
    source = overlay.source_vector([row, twin, unique, modified])
    modified["content"] = unique["content"]
    output = overlay.source_vector([twin, row.copy(), unique.copy(), modified])
    assert list(overlay.source_positions(source, output)) == [1, None, 2, None]
    assert overlay.retained_entry(Entry(None, False), None) == Entry(None, False)


def test_divergence_keeps_first_view_and_quarantines_later_counts():
    observer = overlay.Overlay()
    rows = [SimpleNamespace(verdict=verdict, reason=None) for verdict in ("new", "replay")]
    first = observer.event("ingest", 2)
    observer.compare(first, rows, {1: 9}, 0)
    second = observer.event("ingest", 2)
    observer.compare(second, rows, {0: 10}, 0)

    card = observer.result({"neutral": True})
    assert first["disagreements"] == [
        {"index": 0, "p2": "new", "engine": "known"},
        {"index": 1, "p2": "replay", "engine": "stored"},
    ]
    assert card["totals"]["divergence_affected"] == 1
    assert card["totals"]["both_new"] == card["totals"]["both_known"] == 0
    assert card["totals"]["p2_new_engine_known"] == card["totals"]["p2_known_engine_stored"] == 1
    assert card["views"] == card["head_rules"]["unclassified"] == 2


def test_empty_fallback_counts_only_on_column_access():
    event = {}
    emission = overlay.Emission({"next_occ_id": None}, event)
    assert event == {}
    assert emission["next_occ_id"] is None
    assert event == {"next_occ_fallback_empty": 1}
