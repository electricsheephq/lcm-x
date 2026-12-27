- Fix: a summary made during a compaction that covered more than about 13 large tool results knew only the tool, the size
  and the file name of the oldest ones. Now they share the same room, and in our tests up to 60 were read with their start
  and their end, only shorter. With many more, or in mixed scripts, the oldest can still be left out (#4000).
