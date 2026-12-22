- Fix: a large tool result that is stored twice no longer stops compaction. When a summary would end at the first copy, its
  messages were matched to the store again on their own, the result jumped to its later copy, and the finished summary was
  refused ("source coverage is not contiguous") on every pass. The rows found for the whole list are now used instead (#3761).
