- Fix: in a very large store, the first messages after a start no longer wait half a minute or fail with `database is
  locked`. When Hermes starts and the last check is a day old, LCM-X checks its whole word index, and nobody could write
  meanwhile. The check now starts only when nobody has written for a minute, and stops as soon as this Hermes writes. It
  also stops after four seconds, because another Hermes process may be waiting. `/lcm doctor` says when the last of these
  checks passed (`index_checks`), when one is overdue, and when an index is too large for it (#4119).
