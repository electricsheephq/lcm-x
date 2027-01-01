- Fix: a helper whose chat Hermes compacted twice or more could leave wrong rows in the store (#4129). LCM-X could store
  Hermes' own summary as if a person had written it, shortened tool results, and some messages twice. Rarely, a message
  said again in the same words was missing. This is now right in most cases. A few extra rows can still appear, for
  example when Hermes drops a compaction and shortens tool results instead. Rows that are already stored stay as they are.
