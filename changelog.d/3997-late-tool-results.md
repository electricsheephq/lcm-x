- Fix: with background summaries on, a tool result that arrived only after your next message could make the next
  compaction throw every prepared summary away, and you waited. They now usually end elsewhere and are used (#3997).
