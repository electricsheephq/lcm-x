- Changed: LCM-X can prepare older messages while you or a helper are working if both the chat model
  and the summary route are hosted. It checks again before each call, including after a settings change.
  This can shorten the next compaction and can cost more if you leave the chat before using the summaries.
  A shared provider limit can delay your requests. A quota refusal during a turn sends that route back to
  preparing only between turns, even after you switch chat models (#3806).
