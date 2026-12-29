- Change: LCM-X prepares summaries between turns so compaction can take seconds instead of a minute.
  This can send about two and a half times as much text to the summary model. Set
  `LCM_BACKGROUND_LEAF_PREP_ENABLED=false` to turn it off. Preparation stays off for local or
  unknown summary routes and one-slot models unless you explicitly turn it on (#787).
