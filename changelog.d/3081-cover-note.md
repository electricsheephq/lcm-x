- New: Opt into cover notes with `LCM_COVER_NOTES_ENABLED` (off by default).
  When a large backlog of stored messages has already left the chat, a note records
  the count and dates so compaction can reach the visible chat sooner. Daily
  rollups omit the covered stretch. If the host sends a covered message again,
  it leaves the prompt and remains available through `lcm_expand` and `lcm_grep`.
