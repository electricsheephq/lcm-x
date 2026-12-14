- Fix: With a slow summary model (when one of the last eight calls took more than about one minute)
  a long chat no longer stops compacting when its older summaries need to be merged, and messages no
  longer leave the live context for that reason. Where one compaction has no time for both, the merge
  and the next summary now take turns.
