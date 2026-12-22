- Fix: a model whose summary was cut off at the length limit keeps the same limit on the second, shorter try, when the
  time allows it. Before, the limit was halved together with the target, so a model that writes long was cut off again:
  compaction kept only a truncated text, and day, week and month summaries stayed unbuilt (#3752).
