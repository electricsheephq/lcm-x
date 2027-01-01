- Fix: in a very large store, the first messages after a start no longer wait half a minute or fail with `database is
  locked`. When Hermes starts and the last check is a day old, LCM-X checks its whole word index, and nobody could write
  meanwhile. The check now starts only when nobody has written for a minute, and stops as soon as this Hermes writes. It
  also stops after four seconds, because another Hermes process may be waiting; a large store gets up to 25 seconds after
  a longer quiet. `/lcm doctor` says when the last of these checks passed (`index_checks`) and when one is overdue (#4119).
