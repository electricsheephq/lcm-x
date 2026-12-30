- New summaries use message times to make dates like “yesterday” clearer. Search shows the time
  range of the messages behind a summary. Existing summaries keep their text. LCM-X no longer adds
  a `Covers:` line. Time labels can add up to half a batch without displacing text or tool
  previews. If they would exceed that allowance or the known request limit, the writer skips them.
  To restore the old defaults, set
  `LCM_SUMMARY_PROMPT_VERSION=1`, `LCM_SUMMARY_INPUT_STAMPS=false`, `LCM_SUMMARY_CITATION_DATES=false`, `LCM_RECALL_SUMMARY_EVENT_TIME=false` and restart.
