- Fix: preserve parent messages that an empty compression child skips through host message UID
  recognition, so later compaction can still reach them. Refs #3299.
