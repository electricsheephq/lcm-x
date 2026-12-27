- Fix: after a compaction, a tool result could disappear from the chat until a later summary reached it.
  When a message arrives during a turn and Hermes joins it to a tool call, or when the result was stored
  late, the chat now keeps the call with its results until the summary reaches them (#2934).
