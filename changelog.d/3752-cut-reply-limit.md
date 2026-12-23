- Fix: when the last summary model (the only one, or the last fallback) is cut off at the length limit, it keeps the same
  limit on the second, shorter try if the time allows it. Before, the limit was halved together with the target, so a model
  that writes long was cut off again: compaction kept only a truncated text, and day summaries stayed unbuilt (#3752).
