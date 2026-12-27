- Fix: after a long run of tool calls, compaction could hand Hermes an empty chat or just the latest question.
  If no summary takes their place, LCM-X keeps the task-list heading and the opening replies and tool calls.
  Large tool results may appear as references. An ignore pattern can still exclude an opening exchange.
  A question attached to a preserved task list can still disappear from the active chat after a successful summary.
