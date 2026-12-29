- Changed: with background leaf and merge preparation and a depth target, a compaction that used prepared summaries no longer
  waits for the model once the prompt is low enough. It stays above the depth target then. A summary merge that is due waits
  for the background, unless the summaries have grown to twice their budget. The background now also prepares deeper merges
  and keeps up to eight. Without one of the three settings nothing changes (#3439).
