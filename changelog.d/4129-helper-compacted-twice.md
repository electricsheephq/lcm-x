- Fix: when Hermes compacted a helper's chat twice, LCM-X could store Hermes' summary as if a person had written it, store
  messages again, or miss one that was said again in the same words (#4129). LCM-X now recognises the list that Hermes
  hands over again, also when the shortened chat is still too long and is compacted once more. Rarely, a message can still
  be stored twice or be missing. If Hermes drops a compaction, its summary and shortened tool results can still be stored.
  Rows that are already stored stay as they are.
