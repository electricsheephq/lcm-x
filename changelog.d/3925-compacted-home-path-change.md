- Fix: when Hermes' home folder moves, is copied to a new path, or is reached through a link, a chat that was
  compacted before no longer stores its open messages a second time on the first turn (#3925). A home opening its own
  unshared `<home>/lcm.db` (or a link to the same directory) now accepts a compaction proof written by an unshared
  own-home store and its joined summary descriptors under the new home path, while two distinct homes sharing one
  database still refuse each other's proofs.
