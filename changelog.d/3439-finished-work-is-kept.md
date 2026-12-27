- Fixed: a summary that the background had finished while a compaction ran was thrown away, although it was paid for. It
  is now kept and used by the next compaction if it still fits. `/lcm status` and the log count what was kept late and
  what was dropped (#3439).
