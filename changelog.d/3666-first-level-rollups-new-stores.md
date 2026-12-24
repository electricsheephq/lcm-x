- Changed: New stores build day, week and month rollups from first-level summaries (#3666) and not from merged summaries
  of several days. This puts facts under the right day where a first-level summary stays within one day. Below about
  24,000 tokens a day one covers two or more days, and up to about twice that, many still cross midnight: their facts can
  still stand under the wrong one of these days. A store counts as new if it has no rollup tables when this release opens
  it with rollups on. Stores that already have them keep the older way. `LCM_ROLLUP_FROM_FIRST_LEVEL=true` or `false`
  wins on every store, and `/lcm rollups` shows which way a store builds. Do not set `false` on a new store and unset it
  later: the days built meanwhile hold up their week and month until you rebuild them.
- Changed: A summary call for a week or month built from first-level summaries may take 600 seconds, unless you have set
  a summary time limit; all other rollup calls keep 120. Exactly 120 as `auxiliary.compression.timeout` in the Hermes
  profile does not count as set, because older Hermes versions saved that default there; `LCM_SUMMARY_TIMEOUT_MS=120000`
  does. A build or `/lcm rollups rebuild` can take minutes, sometimes much longer. After a crash in the middle of a
  build, background builds leave that period alone for 25 minutes, not 15, in every store. If your model server takes
  one request at a time, a compaction can wait for a build and then store cut text: set
  `auxiliary.compression.max_concurrency: 1` (no rollup is then built by itself). `LCM_SUMMARY_TIMEOUT_MS=120000` only
  shortens the wait, and weeks and months that need longer then fail and are tried again later.
