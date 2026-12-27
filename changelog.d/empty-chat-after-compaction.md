- Fix: after a long run of tool calls, compaction could hand Hermes an empty chat or just the latest question.
  LCM-X now tries to summarise the earlier work. If it cannot, it keeps the chat and tries again later.
  A question attached to a preserved task list can still disappear from the active chat after a successful summary.
