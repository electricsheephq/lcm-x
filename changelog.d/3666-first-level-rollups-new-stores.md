- Changed: New stores build day, week and month rollups from first-level summaries (#3666), so a day's rollup is written
  from that day and not from merged summaries of several days. A store counts as new if LCM-X never created rollup tables
  in it before this release. Stores that already have them keep the older way and are not changed.
  `LCM_ROLLUP_FROM_FIRST_LEVEL=true` or `false` wins on every store. Do not set `false` on a new store and unset it later:
  the days built meanwhile hold up their week and month until you rebuild them.
- Changed: A summary call for a week or month rollup may take 600 seconds instead of 120, on every store, unless you have
  set a summary time limit. `/lcm rollups rebuild` uses the same limits, so a week or month can take up to 20 minutes with
  one summary model, and longer if the model keeps sending text.
