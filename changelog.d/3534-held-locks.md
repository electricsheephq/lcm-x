- Fix: one read of the store's files inside a Hermes process no longer lets another program delete the log in use (#3534).
  SQLite's locks belong to the whole process, and any direct open and close of `lcm.db` or `lcm.db-shm` in it drops them:
  an export or a full clone of a profile, or a script that copies the files. The next other program that closed the store
  then deleted its log, and the store was damaged. While an agent has the store open, LCM-X now holds the two long-lived
  locks itself as well, where no other code can drop them (Linux and macOS, where the file system allows it). Restart every
  Hermes process after the update: one that still runs an older LCM-X has no such protection. When somebody puts a backup
  over `lcm.db` while Hermes runs, the next opening lets go of the old store's locks, so the backup opens as it did before. A direct read during a write
  or a search can still do harm, and a short moment remains while the last agent on a store closes. So the rules in the
  operator guide stay. Restore a backup only with every Hermes process stopped: a backup put over the store while Hermes
  runs can still be damaged once another program opens it.
