- Fix: a chat that got stuck because Hermes had cut words out of LCM-X's summary compacts again after the update, with
  nothing to do by hand (#4106). Before v0.34.3 a summary could hold the literal tag `<memory-context>`. Hermes takes that
  tag out of its list, and the words between a pair of them, so LCM-X no longer knew its own summary and every compaction
  stopped (`selected leaf chunk lacks raw store lineage`). Now LCM-X also knows the summary in the form that Hermes
  leaves, with the default `LCM_HOST_MESSAGE_UID=shadow`. Any other change to a summary is still refused. One rare form
  stays stuck: a pair of tags that opens in one part of the summary and closes in another. `/new` gets you out of it.
- Fix: the way out of a stuck chat no longer gives up at an intact summary at the top of the list. It starts at the first
  real message (#4106).
