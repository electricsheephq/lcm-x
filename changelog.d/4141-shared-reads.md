- Fix: when a search and a compaction read the same store at once, each now gets its own SQLite statement.
  Before, one read could fail with “bad parameter or other API misuse”, miss a row or get the other chat's row.
