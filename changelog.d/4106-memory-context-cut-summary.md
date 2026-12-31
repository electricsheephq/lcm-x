- Fix: a summary that holds the literal `<memory-context>` tag and was written before v0.34.3 is recognised again after
  Hermes cuts the tag out of its list. Hermes removes the tag, and the words between a pair of them, through its own
  `sanitize_context`; LCM-X now accepts that cut form of a stored part as one more rendering of it, for texts that hold
  the tag only. Before, the head was no longer taken for a summary and became the whole leaf chunk
  (`selected leaf chunk lacks raw store lineage`), so every compaction pass stopped. Any other change to a summary is
  still refused.
- Fix: the stuck-window refusal scan skips a pure, DAG-verified summary head (one with no text behind it) instead of
  refusing it with `no_stored_original`, so the refusal proof starts at the first real row and the recorded window can
  be reset. Unverified summary-shaped text stays content (#4106).
