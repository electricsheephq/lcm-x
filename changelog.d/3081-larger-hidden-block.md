- Fix: Compaction can summarise more of the older messages that are still stored
  but no longer shown in the chat. Each larger block gets one attempt. On failure,
  compaction returns to the usual size for that chat until the engine restarts.
