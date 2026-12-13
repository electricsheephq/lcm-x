- Fix: Compaction can summarise more of the older messages that are still stored
  but no longer shown in the chat. Each larger block gets one attempt. If it brings
  no summary, that model gets the usual size for a day, or until Hermes restarts.
