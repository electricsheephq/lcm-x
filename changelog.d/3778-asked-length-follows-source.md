- Fix: The summary of a quiet day, week or month is asked to be at most half as long as the text it is made from. Until
  now a day was asked for 5,000 tokens and a week or month for 20,000, even when there was less text than that. Replies
  that were not shorter than their source were thrown away. After the second one the period had no summary, or, in
  stores whose summaries of days began in an older release, a full copy of its source, which stays until the period
  changes or is rebuilt. Days from 10,000 tokens and weeks
  and months from 40,000 are asked for the same length as before. A shorter length that you set yourself
  (`LCM_ROLLUP_DAILY_TARGET_TOKENS`, `LCM_ROLLUP_AGGREGATE_MAX_TOKENS`) stays, a longer one stops at half of the source.
  A period that failed before the update may be tried again after its wait of at most 24 hours, by the next pass that
  builds summaries (#3778).
