- Fix: when a search and a compaction read the same store at once, each now gets its own SQLite statement. Before, a read
  could fail with "bad parameter or other API misuse", find nothing although the row was there, or get another row. That
  could end a compaction with an error. It was rare (#4141).
