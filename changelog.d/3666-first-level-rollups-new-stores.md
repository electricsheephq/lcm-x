- Changed: New stores build day, week and month rollups from first-level summaries (#3666) and not from merged summaries
  of several days. This puts facts under the day they were said on, with the exceptions named in the entry on a day's
  own messages. A store counts as new if it has no rollup tables when this release opens it with rollups on. Stores that
  already have them keep the older way. `LCM_ROLLUP_FROM_FIRST_LEVEL=true` or `false` wins on every store, and `/lcm
  rollups` shows which way a store builds. Do not set `false` on a new store and unset it later: the days built
  meanwhile hold up their week and month until you rebuild them.
- Changed: A summary call for a day may take 300 seconds and one for a week or month 600, in every store, unless you
  have set a summary time limit. With a slow model, for example a local one that writes 25 to 40 tokens a second, 120
  seconds could be too few for the weeks of a busy chat, and at 25 to 30 tokens a second also for most days of a very
  busy one. Exactly 120 as `auxiliary.compression.timeout` in the Hermes profile does not count as set, because older
  Hermes versions saved that default there; `LCM_SUMMARY_TIMEOUT_MS=120000` does. A build or `/lcm rollups rebuild`
  can take minutes, sometimes much longer. After a build that no model answered, LCM-X ends the work that this
  compaction started; the next one takes it up again. After a crash in the middle of a build, background builds leave
  that period alone for 25 minutes, not 15, in every store. If your model server takes one request at a time, a
  compaction can wait for a build and then end without a new summary: set `auxiliary.compression.max_concurrency: 1`
  (no rollup is then built by itself). `LCM_SUMMARY_TIMEOUT_MS=120000` only shortens the wait, and days, weeks and
  months that need longer then fail and are tried again later.
