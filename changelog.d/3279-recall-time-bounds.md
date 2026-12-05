- New: `lcm_recall` accepts inclusive `time_from` and `time_to` bounds across
  keyword, chunk, and summary retrieval. Summary spans match by overlap, and
  bounded responses include the applied `time_window` (#3279).
- Changed: a time-bounded semantic or hybrid `lcm_grep` still answers through the full-text fallback, whose
  reason now reads "time-scoped queries use the full-text fallback"; with #3285 that fallback also returns
  current-session summaries whose covered span overlaps the window, where it used to return raw messages only.
  The `lcm_grep` `time_from`/`time_to` descriptions say so (one tool-schema change together with `lcm_recall`'s).
- Fixed: `lcm_recall` keeps delivery neighbors, summary source references, and
  copy occurrences inside the requested window. An empty window over a healthy
  vector index reports full coverage, and routed replica responses retain the
  applied window.
- Fixed: On read-only stores whose summary table lacks a span column, summary
  hydration no longer fails; `lcm_recall` there now returns summaries where it
  silently returned none.
- Fixed: `lcm_recall` and `lcm_grep` reject non-finite timestamps, including
  numeric bounds that overflow to infinity.
