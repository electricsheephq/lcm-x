- Fix: rare cases in `lcm_recent` (#4032). A stored copy of a summary no longer shows its raw text when a compaction took the
  summary along to a new session, or when two copies stand in one message. In a messenger chat a session is no longer proven
  to be from here by summaries that name each other, and the first words of a summary kept as a file are left out.
