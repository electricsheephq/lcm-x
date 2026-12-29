- Removed: facts that a model wrote down from each message, the tool `lcm_query_state` that read them, and `/lcm assertions
  rebuild` (#1246). They were off by default and nobody measured a gain. The settings were `LCM_ASSERTIONS_ENABLED`,
  `LCM_ASSERTION_EXTRACTION_ENABLED`, `LCM_ASSERTION_EXTRACTION_MODEL`, `LCM_ASSERTION_EXTRACTION_MAX_SOURCES_PER_PASS`
  and `LCM_ASSERTION_EXTRACTION_TIMEOUT_SECONDS`. `lcm_recall` and `lcm_grep` find the messages themselves. The three
  tables of a store that had them on stay as they are, also for a way back to an older release. `lcm_retrieve` no longer
  offers `lcm_query_state` as a search. A non-default or invalid setting logs once at start that it was removed in
  v0.36.0 and has no effect.
