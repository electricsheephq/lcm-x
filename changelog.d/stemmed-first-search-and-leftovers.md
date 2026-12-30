- Removed: `LCM_RECALL_GREP_STEMMED` (let `lcm_grep` look for word forms in its first search). It was off by default and
  has no measurement. `lcm_grep` looks for the words as typed and goes on with other forms by itself when that brings
  nothing useful. A query with `OR` is searched only as typed, so name each form in it (`invoice OR invoices`); for the
  best hits first pass `sort: "relevance"`.
- Removed: four settings whose function went earlier: `LCM_NATIVE_RECOVERY` (v0.25.0),
  `LCM_CACHE_FRIENDLY_CONDENSATION_ENABLED`, `LCM_CACHE_FRIENDLY_MIN_DEBT_GROUPS` and
  `LCM_LARGE_OUTPUT_TRANSCRIPT_GC_ENABLED` (v0.30.0). A value other than the default gives one line in the log at start,
  the same as for every removed setting. What they once wrote into a store stays readable. `lcm_status` no longer shows
  the two cache-friendly ones.
