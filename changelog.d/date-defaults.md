- New summaries use message times to work out dates like “three days ago”. A tilde marks an
  estimated time. Search shows when the messages behind a summary were written. Old summaries
  keep their text, including any `Covers:` line. New ones omit that line. LCM-X picks the
  messages first, even when preparing a summary in the background. It leaves out time labels
  if they would crowd out messages or tool previews. This happens most often in
  windows under 64,000 tokens. To restore the old defaults, set `LCM_SUMMARY_PROMPT_VERSION=1`,
  `LCM_SUMMARY_INPUT_STAMPS=false`, `LCM_SUMMARY_CITATION_DATES=false` and
  `LCM_RECALL_SUMMARY_EVENT_TIME=false`, then restart the agent.
