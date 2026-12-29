- Fixed: while the summary model did not answer, LCM-X only shortened the list, with one of your messages behind its
  own summary in the same row. After a restart, or a pause that made Hermes start a new engine, that row was stored as
  if you had written it, one more after every such cut (#1286). When the summaries were long (above 100,000 characters
  or from 25,000 tokens on, more in a window above 250,000 tokens), the row was also moved to a file, and the agent saw
  a reference where its summaries had stood until a compaction worked again. LCM-X now knows the row when each message
  behind its summary is stored already, word for word under its own id; blanks that Hermes cut off the end of a message
  make no difference. The request that LCM-X puts in front of its summary no longer hides the summary either, if that
  request is one stored message that a summary covers. In every other case the row is stored as before: with a message
  that was edited, with `LCM_HOST_MESSAGE_UID=off`, and with Hermes' setting `compression.in_place: false`, where the
  message belongs to the session before.
