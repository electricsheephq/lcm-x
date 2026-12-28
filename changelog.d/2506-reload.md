- Fix: Chats open across a plugin reload keep read-only lookups, LCM-X compaction and the replacement store’s locks when the old engine closes.
  After the update to this version, restart Hermes once: an older LCM-X in the same process doesn't know the shared locks yet.
  Thanks to @supplefrog and @DKshad0w (#2506, #4016).
