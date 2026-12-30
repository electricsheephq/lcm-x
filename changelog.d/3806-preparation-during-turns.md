- Changed: On hosted summary models, LCM-X can prepare older messages while you or a helper are working.
  This can shorten the next compaction and can cost more if you leave the chat before using the summaries.
  A shared provider limit can delay your requests. A quota refusal during a turn sends that route back to
  preparing only between turns. Local and unknown routes still wait for quiet (#3806).
