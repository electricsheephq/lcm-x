- Fixed: automatic compaction stopped for good with `summary result rejected at level 3; 0 leaves written,
  backlog kept` when the compression route was a reasoning model. Such a model spends the summary's output
  ceiling on thinking before writing any text, so the reply came back empty or cut mid-envelope; the chain read
  that as a contract violation, opened the route's circuit and escalated into a *smaller* budget, which
  truncated even sooner. A reply that stops at `max_tokens` is now a budget signal: the route gets no rejection
  event, and the chain retries once with a larger ceiling (3x, or the visible-text budget plus twice the reported
  reasoning spend, capped at 32768) and with thinking asked off for that retry (#3752).
