- Fix: with background summaries on, a summary that covered more than about 12 large tool results in a row knew only the
  tool, the size and the file name of the oldest ones. It now reads the start and the end of each, in all chats we
  played with up to 100 of them at the default size; such a summary covers fewer messages instead. With very small chunks
  or many calls in one message some can still be missing (#3997).
