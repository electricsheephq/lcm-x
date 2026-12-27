- Fix: after a long run of tool calls, compaction could hand Hermes an empty chat or just the latest question.
  Without a replacement summary, LCM-X restores the task-list heading. Large tool results may appear as references.
  If no cap cuts the front of the chat, opening replies and tool rows stay. Those from an ignored question
  leave only if other rows remain. If an assembly or recovery cap cuts the front, LCM-X still removes
  any replies and tool rows left at the start of the chat.
  A question attached to a preserved task list can still disappear from the active chat after a successful summary.
