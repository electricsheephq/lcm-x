- Fix: a chunk backfill that stops because the chunk embedding model was changed while a rejected request was being
  split now releases its lease, so the backfill for the new model starts at once instead of being refused until the
  lease expires, 10 minutes by default (#3763).
