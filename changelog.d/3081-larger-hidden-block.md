- Fix: Compaction can summarise more of the older messages that are still stored
  but no longer shown in the chat. If the summary model cannot handle the larger
  request, compaction goes back to the usual size for that chat.
