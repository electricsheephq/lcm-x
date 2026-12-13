- Fix: `@folder:`, `@file:` and Hermes' file browser leave the store's files alone while LCM-X uses them (#3534). They
  opened `lcm.db` inside the running process, which then lost its file locks. With a second process writing to the same
  store, that could damage it. The store now goes on Hermes' list of open databases, and as soon as it is there, these
  three leave its files alone. One thing changes for you: from then until Hermes restarts, the file browser refuses to
  open, download or rename `lcm.db`, and to rename its folder. Use `/lcm backup` for a copy. Two things are still a
  danger: exporting or fully cloning a profile from a running Hermes, and a script or plugin that opens these files
  itself inside a Hermes process. The operator guide says what to do instead.
