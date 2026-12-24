- Fix: a compaction no longer reads the whole stored chat again for each stored-away tool output in the list. In a chat with tens of thousands
  of stored messages these reads could take minutes before the first summary and use up the compaction's time limit, so that the list stayed
  long. `LCM_IGNORE_MESSAGE_PATTERNS` drops the same messages as before.
