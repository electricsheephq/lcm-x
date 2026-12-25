- Changed: without search by meaning, or when it failed or ran out of time, `lcm_recall` now keeps good word matches
  of older chats on the page when the model calls it. The bonus for recent messages used to move nearly every recent hit
  above a much better match of an older chat; now only the next few recent hits can pass the best match. A changed fact whose newer message uses
  other words than the question now more often shows its old value, with its date, instead of nothing. The printed
  `score` of these calls is up to 3.6 times as large. Memory added without a call, the evidence tools, `lcm_grep` and
  every search that also found something by meaning keep their order.
- Added: a hit of the model's own `lcm_recall` that has no event date (stored before v0.25.0, imported, or a summary) now
  says when it was stored: `"stored": "2026-07-03"`. Without any date a model often gave an outdated value as today's.
