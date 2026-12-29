- Fix: With background preparation on, you wait less often for summaries during a long chat.
  More summaries are ready to use when Hermes needs them. If a tool call and its results are
  larger than one piece, a late result can still drop out of view until a later summary covers it (#2934).
