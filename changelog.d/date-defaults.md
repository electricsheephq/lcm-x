- Prompt 4 gives the summary writer message times when they fit. A tilde marks a save time or a
  time carried over from another message. If the model refuses the request for size, LCM-X tries
  the same messages without labels using prompt 1 before shortening it, even on a larger first try.
  Level-3 copies omit labels, even when cut short. If no route is available, LCM-X stores a small
  piece whole when it fits without labels.
  A shared store keeps its time zone when the Hermes home changes. Other prompt versions keep labels off
  by default. LCM-X no longer adds dates to ticket numbers or citations. It still reads
  `LCM_SUMMARY_CITATION_DATES` and ignores it. Old summaries and verbatim merges keep their text.
  LCM-X removes copied coverage lines from model-written merges and asks the writer to mark
  missing dates as unknown. Search shows the time range of the messages behind a summary.
