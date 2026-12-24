- Fix: a chat with very many tools or very long instructions no longer compacts on almost every turn because its summaries fill the
  room that is left (#2854). When the system prompt and tools take more than half of the compaction threshold (48,000 tokens in a
  window of 128,000), LCM-X now merges older summaries sooner, so that they take a quarter of the rest, and at least a twelfth of the
  threshold. The agent then sees shorter summaries of the oldest turns; every message stays stored and can be looked up. Other
  chats, and chats with `LCM_SUMMARY_PREFIX_TARGET_TOKENS` or `LCM_SUMMARY_PREFIX_TARGET_RATIO` set, stay as they were.
