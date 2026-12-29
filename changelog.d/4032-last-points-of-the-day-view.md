- Fix: three rare cases in `lcm_recent` (#4032). A stored copy of a summary no longer shows its raw text when a compaction
  took the summary along to a new session, when two copies stand in one message, or when the message was kept as a file. New
  words in a branch are shown, too, if both chats got the same report later. A summary whose list of sources is damaged no
  longer counts as said in this chat.
