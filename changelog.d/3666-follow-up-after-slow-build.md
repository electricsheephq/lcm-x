- Fix: Where rollups are built from first-level summaries (#3666), a build that takes longer than 5 seconds no longer
  ends the work after a compaction while other closed days, weeks or months wait. Before, it could end there, and a chat
  that compacts rarely fell further and further behind. The limit on summary calls and a failing model still end it; the
  rest waits for a later pass.
