- Fix: compaction tries to take the next stored messages in when only messages without a stored row of their own would
  be left to summarise, for example messages that an earlier summary already covers (#3006). Before, it paid for a
  summary of them, usually refused it with "selected leaf chunk lacks raw store lineage", and did the same on the next
  turn. A chat in which every chosen message is already summarised can still stop there, and can still pay for a refused
  summary.
