- Changed: when no message holds the exact words of an `lcm_grep` query, its second try now also finds other forms of the
  words, for example `invoice` for `invoices`, and it runs for a single word too. Queries that find their exact words,
  quoted phrases, prefixes, file names and error codes answer as before (Refs #1021).
