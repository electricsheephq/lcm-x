"""Fixed inputs for tests that compare summary prompts or their token boundaries."""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

PLAIN_SUMMARIES = dict(summary_prompt_version=1, summary_input_stamps=False,
                       summary_citation_dates=False, recall_summary_event_time=False)


@pytest.fixture
def fixed_summary_time(monkeypatch):
    """Keep the stored labels and the prompt's independent Now line equal across runs."""
    from hermes_lcm import store, summary_stamps

    now = datetime(2026, 1, 15, 12, tzinfo=timezone.utc)
    # Give only the store a fixed wall clock. Workers still need their own timers.
    clock = SimpleNamespace(**vars(store.time))
    clock.time = now.timestamp
    monkeypatch.setattr(store, "time", clock)
    monkeypatch.setattr(summary_stamps, "_summary_now", lambda: now)
