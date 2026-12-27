- Fix: in rare cases, compaction could hand Hermes an empty chat after a long run of tool calls.
  If shortening the tool results leaves nothing to send, LCM-X now goes on to summarise the earlier messages.
