- Fix: a summary made during a compaction that covered more than about 13 large tool results knew only the tool, the size
  and the file name of the oldest ones. Now they share the same room, and each is read with its start and its end, only
  shorter (#4000).
