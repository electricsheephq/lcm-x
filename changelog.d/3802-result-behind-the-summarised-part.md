- Fix: a tool result stays with its call when the summarised part of a chat ends between the two (Refs #3802). After a
  compaction that was stopped or cut off, the next one took the call out of the list. Hermes then dropped the result, though
  no summary had read it. Now the call and all its results stay until a summary covers them.
