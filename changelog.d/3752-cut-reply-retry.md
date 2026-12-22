- Fix: a summary reply that the model could not finish within the length limit gets one more try before LCM-X falls back to
  the shorter level: half the target length, with the same limit. A model that writes long was cut off at both levels before,
  so compaction stopped early and day, week and month summaries stayed unbuilt (#3752).
