- Prompt 4 gives the summary writer message times when they fit. A tilde marks a save time or a
  time carried over from another message. If the model refuses the request for size, LCM-X tries
  the same messages without labels before shortening it. Other prompt versions keep labels off
  by default. LCM-X no longer adds dates to ticket numbers or citations. It still reads
  `LCM_SUMMARY_CITATION_DATES` and ignores it. Old summaries keep their text. New merges omit
  copied coverage lines and ask the writer to mark missing dates as unknown. Search shows
  the time range of the messages behind a summary.
