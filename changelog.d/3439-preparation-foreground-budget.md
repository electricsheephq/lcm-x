- Changed: with background leaf and merge preparation and a depth target, automatic compaction still uses ready summaries
  down to the target. When preparation falls behind, it keeps the ordinary time limits and can leave more recent messages
  in full until the next compaction. A typed `/compress` is unchanged (#3439).
