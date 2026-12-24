- Fix: The summary of a quiet day, week or month is asked to be at most half as long as the text it is made from. Until
  now a day was asked for 5,000 tokens and a week or month for 20,000, even when there was less text than that; replies
  that were not shorter than their source were thrown away, and after the second one the period had no summary.
  Nothing changes for days from 10,000 tokens and for weeks and months from 40,000. A shorter length that you set
  yourself (`LCM_ROLLUP_DAILY_TARGET_TOKENS`, `LCM_ROLLUP_AGGREGATE_MAX_TOKENS`) stays, a longer one stops at half of
  the source. A period that failed before the update is tried again at its next attempt, at most 24 hours later (#3778).
