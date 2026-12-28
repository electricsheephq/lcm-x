- Fix: a tool call and its result are no longer stored a second time when the chat shows the result in another form than the store. That
  happened after a stopped or crashed turn, once Hermes had built the agent anew: with an older, large result that a compaction had
  replaced by a pointer to a file, and with a stopped tool whose result Hermes shows as `[Orphan recovery: …]`. Hermes keeps the
  message's id in both cases, and LCM-X now uses it. The copies could also keep later compactions from putting a stored summary to use (#3073).
