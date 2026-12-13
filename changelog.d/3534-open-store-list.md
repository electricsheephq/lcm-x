- Fix: Hermes leaves the store's files alone while LCM-X uses them (#3534). `@folder:` on the Hermes folder, `@file:` on
  `lcm.db` and the file browser opened them inside the running process, which then lost all its file locks. With a second
  process writing to the same store, that could damage it. The store is now on Hermes' list of open databases. One
  thing changes for you: while Hermes runs, the file browser refuses to open, download or rename `lcm.db`. Use
  `/lcm backup` for a copy. A script or plugin that opens these files itself inside a Hermes process is still a danger.
