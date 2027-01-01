- Fix: With background preparation on, you wait less often for summaries during a long chat.
  Preparation learns the model's speed even when you never wait. It tries a longer piece
  once if recent summaries were fast enough. If that fails,
  it goes back to the usual piece. If a tool call and its results are
  larger than one piece, a late result can still drop out of view until a later summary covers it (#2934).
