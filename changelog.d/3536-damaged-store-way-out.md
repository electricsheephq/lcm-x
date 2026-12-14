- Fix: LCM-X now tells you what to do when its store is damaged (#3536). Its tools and the `/lcm` commands name the file
  and a new page, [Recover a damaged store](docs/operations/recover-damaged-store.md), also when the store no longer
  opens. Before, they failed with SQLite's bare error, and the doctor could list "issues: none" under the damage. The page
  brought back 4,416 of 4,455 messages in our eight damaged test stores. If only a search index is damaged, the doctor says
  that the repair command is enough.
