- Fix: with background summaries on, a summary that covered more than about 12 large tool results in a row knew only the
  tool, the size and the file name of the oldest ones. It now reads the start and the end of each, in our tests up to
  100 in a row; such a summary covers fewer messages instead (#3997).
