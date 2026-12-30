- Fix: a chat with large messages or pictures goes on compacting when Hermes puts the last reply back into the list (Refs
  #1162). Hermes keeps the reply it has just delivered in view after a compaction, though a summary already covers it. When a
  large message stood behind it, the next compaction found nothing to summarise and gave up, again and again, until old turns
  were cut out of the agent's view. The reply now leaves the list when the summaries in front of it cover it.
