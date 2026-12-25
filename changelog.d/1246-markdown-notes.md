- Removed: the daily Markdown notes that an extra model call wrote before a compaction (`LCM_EXTRACTION_ENABLED`,
  `LCM_EXTRACTION_MODEL`, `LCM_EXTRACTION_OUTPUT_PATH`; #1246). They were off by default and nobody measured a gain. The
  summaries keep decisions, and `lcm_recall` and `lcm_grep` find the messages. Notes already written stay. If one of the
  settings is not at its default, the log says once at start that it was removed in v0.36.0 and has no effect.
