- Fix: in a very large store, the first messages after a start no longer wait half a minute or fail with `database is
  locked`. About once a day LCM-X checks its whole word index, and nobody could write meanwhile. The check now starts
  only when nobody has written for three minutes, and stops as soon as a message comes. It also stops after four
  seconds, because another Hermes process may be waiting; a large store gets up to 25 seconds after a longer quiet.
  `/lcm doctor` says when each index was last checked (`index_checks`) and when a check finds no quiet time (#4119).
