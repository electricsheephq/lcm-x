- Fix: a chat goes on compacting when you press Stop during a compaction, also if an earlier tool call was cut off (Refs #3802).
  A restart can store a cut tool call a second time, and no summary takes that copy in. After the Stop, LCM-X then took messages
  that already had a summary for new ones: it paid for a summary that it could not store ("selected leaf chunk lacks raw store
  lineage"), and the prompt stayed over the limit, turn after turn, until `/new`. Now an exact second copy no longer stops it.
