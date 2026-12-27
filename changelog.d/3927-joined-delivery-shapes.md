- Fix: three edge shapes of a message delivered during a turn (`hermes send`) no longer drop the delivery or store
  the surrounding exchange again (#3927): a reply beside the delivery that quotes `CONTEXT SUMMARY`, a later delivery
  arriving after deliveries on both sides of a stored reply before the user writes again, and a stamped delivery
  directly before a plain reply on a host that keeps message timestamps. Known limitation (unchanged from `main`,
  lossless): when deliveries land on both sides of a stored reply before the first ingest, that initial joined row
  still stores the middle reply text alongside the two deliveries; later deliveries on the same row then store only
  the new text.
