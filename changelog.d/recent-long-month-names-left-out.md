- Fix: a finished month or week can have too many active days to show beside its stored text, at the default limit a
  month with ten or more. `lcm_recent` then answers with that text alone, and now it also names the three newest
  messages that no summary holds yet, counts all of them and gives calls to load the rest from up to four sessions.
  Before, it didn't say that anything was missing.
