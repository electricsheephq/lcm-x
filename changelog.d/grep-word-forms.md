- Changed: when `lcm_grep` finds nothing with all words of a query as typed, its page now also holds messages with other
  forms of the words, for example `invoice` for `invoices`, between the hits it showed before. This also works for a
  single word. The question of the running chat, which is stored before the search, no longer counts as found; it stays
  first. A query that finds all its words, a quoted phrase, a prefix, a lone file name like `config_loader.py` or a
  lone error code answers as before (Refs #1021, #2798).
