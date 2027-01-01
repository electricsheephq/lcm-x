- Fix: a long chat no longer stops compacting because LCM takes its own summary for a message (Refs #3248). When a pass had
  added a summary to the block at the top of the list, the next pass could pick that block as the thing to summarise, find no
  stored message for it and give up. Compaction then paused for ten minutes, the list grew, and in the end old turns were cut
  out of the agent's view. The pass now goes past the block, after the same checks as before: every summary in it is LCM's
  own, none stands there twice, and nothing in it is newer than what is already summarised.
