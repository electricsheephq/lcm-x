- Fix: In stores that build the summaries of days, weeks and months the older way (stores that already had them before
  this release, unless `LCM_ROLLUP_FROM_FIRST_LEVEL` says otherwise), a quiet day, week or month is asked for at most
  half as much text as it is made from. Until now a day was asked for 5,000 tokens and a week or month for 20,000,
  even when there was less text than that. Replies that were not shorter than their source were thrown away. After the
  second one the period had no summary, or, in stores that count days in UTC, a full copy of its source, which stays
  until the period changes or is rebuilt. Days from 10,000 tokens and weeks and months from 40,000 are asked for the
  same length as before. A shorter length that you set yourself (`LCM_ROLLUP_DAILY_TARGET_TOKENS`,
  `LCM_ROLLUP_AGGREGATE_MAX_TOKENS`) stays, a longer one stops at half of the source. A period without a summary is
  tried again by a later pass that builds summaries, usually at least an hour after its last try (#3778).
