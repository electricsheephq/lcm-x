"""#3516 with #1409: a saved list or object has no text preview, so the turn keeps its note; the worker restores it."""
import pytest

from hermes_lcm.externalize import extract_externalized_ref
from tests.test_issue_1409_background_previews import _form_value, _host, _serialize, _stored, engine  # noqa: F401
from tests.test_issue_3516_previews_in_the_turn import _earlier


@pytest.mark.parametrize("form", ("picture", "envelope"), ids=("list", "object"))
def test_a_saved_list_or_object_keeps_its_note_in_the_turn(engine, form):  # noqa: F811
    engine.ingest([_earlier(), *_host("tool", _form_value(form, True))])
    rows = _stored(engine)
    note = rows[-1]["content"]
    assert extract_externalized_ref(note)
    turn, _clipped = _serialize(engine, rows)
    assert note in turn and "[preview:" not in turn
    worker, _clipped = _serialize(engine, rows, saved=True, budget=200_000)
    assert "first words" in worker and "last words" in worker
