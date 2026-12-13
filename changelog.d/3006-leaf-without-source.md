- Fix: a compaction no longer pays for a summary that it cannot save (#3006). When only messages without a stored row of
  their own were left to summarise, for example messages that an earlier summary already covers, LCM-X read them, refused
  the summary with "selected leaf chunk lacks raw store lineage" and did the same on the next turn. It now also takes in
  the messages that the chat still shows further back, as it already did when nothing at all was left. A chat in which
  every chosen message is already summarised can still stop.
