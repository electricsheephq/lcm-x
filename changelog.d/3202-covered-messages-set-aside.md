- Fix: a chat compacts again when the next messages to compact are all covered by a summary already. The pass sets them
  aside and chooses the first new messages behind them. Both leave the chat together with the new summary; if no summary
  can be stored, nothing is set aside (#3202, #2819, #3211).
