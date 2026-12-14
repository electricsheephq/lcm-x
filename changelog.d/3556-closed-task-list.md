- Fix: With Hermes 0.23.6 and newer, a message that Hermes joins behind its own
  task list is stored again. It was missing when a turn broke off after a
  compaction with an open task list and you wrote again.
