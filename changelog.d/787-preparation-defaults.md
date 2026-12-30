- Changed: Long chats can pause for less time because LCM-X prepares summaries between turns
  on hosted models with spare capacity. This can send more text to the summary model.
  Chats without a usable prepared summary keep the usual foreground compaction.
  If compaction overtakes the worker twice, preparation pauses until turns slow down.
  Set `LCM_BACKGROUND_LEAF_PREP_ENABLED=false` and restart Hermes to turn it off (#787, #4026).
