- Changed: On hosted models with spare capacity, LCM-X prepares summaries between turns so long chats can pause for less time.
  This can send more text to the summary model, but typing `/compress` with or without a topic keeps the usual input budget for new summaries.
  To turn preparation off, set `LCM_BACKGROUND_LEAF_PREP_ENABLED=false` and restart Hermes (#787, #4026).
