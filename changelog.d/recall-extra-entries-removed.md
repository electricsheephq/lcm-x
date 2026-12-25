- Removed: `LCM_RECALL_EXTRA_ENTRIES` (short extra entries below the hits of an answer). It was off by default and
  no test showed that it helps. A call can ask for up to 25 hits with `limit`.
