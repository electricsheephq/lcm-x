- Fix: In stores that keep the older way of building rollups, weeks and months no longer wait for the next session start
  when the summary model is slow. After a compaction the background passes now go on until the closed weeks and months
  are built too, not only the days. Before, a build of more than 5 seconds ended the work once the days were done. The
  limit on summary calls still holds.
