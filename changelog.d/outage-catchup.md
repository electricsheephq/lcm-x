- Fix: with background summary preparation on, LCM-X can now catch up after the summary model comes back.
  It publishes summaries of stored messages that an emergency cut took out of view, oldest first, without
  starting a compaction. The summaries appear the next time LCM-X assembles the chat. (#4025)
