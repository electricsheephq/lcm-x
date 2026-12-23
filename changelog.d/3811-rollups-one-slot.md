- Fix: A compaction no longer waits for a rollup build that LCM-X starts by itself where Hermes allows one compression
  call at a time (`auxiliary.compression.max_concurrency: 1`) (#3811). Such profiles, also those with existing rollups, no longer get
  new day, week and month rollups by themselves. Ready rollups stay readable, and `lcm_recent` answers for other days
  from the summaries. `/lcm rollups` says so. To get automatic rollups back, set the value to 2 or more if the model
  can serve two requests at once, or remove the line. There, `/lcm rollups rebuild` warns first and builds with `apply`.
  Build missing days first there, then the week and the month: no later pass does it.
