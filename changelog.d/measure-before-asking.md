- Fix: a compaction that uses summaries prepared between turns no longer asks the model for more when the list is already
  small enough. Old large tool outputs leave that list as references without a call, but LCM-X counted that only after it had
  asked. It now measures the list it hands back first. Without prepared summaries, and with the default settings, nothing changes.
