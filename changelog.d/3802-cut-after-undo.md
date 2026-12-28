- Fix: a chat goes on compacting after `/undo` or `/retry` and a later compaction that did not get through (Stop, a crash, a save that
  failed). LCM-X keeps the rows you took back, so the chat no longer matched the store row for row, the summaries that were already
  stored were not put to use, and each later compaction ended with "selected leaf chunk lacks raw store lineage" until the window was
  almost full. Rows that left the chat may now stand in between if a stored summary covers them (#3802).
