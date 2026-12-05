- Fix: A delayed FTS integrity scan no longer creates the `metadata` table.
  When its database file or `metadata` table is missing, because the path now
  leads to a new database, it leaves that database to its initializer.
  Otherwise it records its claim again and scans; a pass publishes only if
  that claim is still there when the scan ends.
