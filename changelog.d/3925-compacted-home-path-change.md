- Fix: once this version compacts a chat in its own unshared `<home>/lcm.db`, moving or copying Hermes' home folder
  no longer stores the chat's open messages a second time on the first turn (#3925). Reaching the same home directory
  through a link or alias works immediately too. Chats compacted only by an earlier version behave as before until
  their next compaction here, and two distinct homes sharing one database still refuse each other's proofs.
