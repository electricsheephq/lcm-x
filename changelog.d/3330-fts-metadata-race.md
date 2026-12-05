- Fix: A delayed FTS integrity scan now requires its original scan claim before
  running, so it leaves a missing or newly created database to its initializer.
