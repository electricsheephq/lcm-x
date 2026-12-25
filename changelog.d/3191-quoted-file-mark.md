- Fix: with background summaries on, a message or summary that only quotes LCM-X's own file mark (`[Externalized …]`) made
  every compaction throw the prepared summaries away and make new ones while you waited. They are now used where the
  stored message has the same text (#3191).
