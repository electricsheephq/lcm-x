- Fix: a question with ordinary words no longer reads almost every message of a big chat history to find the best
  matches (#3003, #2951). `lcm_recall`, a question to `lcm_memory`, and `lcm_grep` sorted by relevance now rank inside
  the word index first and read only the messages that can still be among the first hits. The hits, their order and
  their fields stay the same. Where the index alone can't show that, the full search runs after it, and that search
  takes a little longer than before. This happens with a single word that stands in more than half of all messages, or
  with a filter that few messages pass.
