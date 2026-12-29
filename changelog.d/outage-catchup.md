- Fix: with background summary preparation on, LCM-X can now catch up after the summary model comes back.
  It publishes summaries of stored messages that an emergency cut took out of view, oldest first, without
  starting a compaction. The summaries appear the next time LCM-X assembles the chat. (#4025)
  Catch-up stops at a complete turn before the cut, keeps sender information for joined questions,
  and retries a busy database on the next turn without paying for the same summary again. (#4027)
  Catch-up replaces a prepared summary if a timestamp or sender changes.
  It can resume after repeated interruptions without waiting for another turn.
  With daily summaries on, a busy database no longer holds up the next turn while catch-up marks days out of date.
