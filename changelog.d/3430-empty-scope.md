- Fix: In a store that has no summaries yet, `lcm_recall` no longer reports every answer as degraded with "summary
  vectors are unavailable". `lcm_grep` in a session without summaries says so in a `note` and no longer counts it as
  degraded (#3430).
