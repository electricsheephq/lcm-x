- Fix: after a compaction, a tool result could disappear from the chat until a later summary reached it.
  When a message arrives during a turn and Hermes joins it to a tool call, or when the result was stored
  late, the chat keeps the call with its results if the group fits the leaf budget (24,000 tokens
  by default). If the model refuses a large input, a smaller retry can still advance past a joined
  call or a late result without crediting rows the model did not read (#2934).
