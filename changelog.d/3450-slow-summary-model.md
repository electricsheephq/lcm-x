- Fix: With a slow summary model (from about one minute per answer) a long chat no longer stops
  compacting when its older summaries need to be merged, and those summaries no longer pile up.
  Where one compaction has no time for both, the merge and the next summary now take turns.
