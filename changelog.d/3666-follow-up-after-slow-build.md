- Fix: Where rollups are built from first-level summaries (#3666), the work after a compaction goes on after a slow build
  until all closed days, weeks and months have been tried, as on stores that build the older way. Before, it stopped after
  one build that took longer than 5 seconds, and a chat that compacts rarely fell further and further behind.
