- Changed: A store that Hermes opens empty, with rollups on, counts its days, weeks and months in the time zone in
  which Hermes tells your agent the date (#3280). "Yesterday" in `lcm_recent`, the day rollups and plain dates in
  `lcm_grep` and `lcm_recall` then mean your day. Before, they were UTC days: in Bangkok the day changed at seven in
  the morning, in New York at seven or eight in the evening. The zone is `LCM_SUMMARY_TIME_ZONE` if you set it, else
  `timezone` in Hermes' `config.yaml`, else the zone of the machine, else UTC. `/lcm rollups` shows it, if
  `LCM_ENABLE_SLASH_COMMAND=1` unlocks that command. The day in `stored`, which `lcm_recall` now shows for a hit
  without a time of its own, is one of these days, too.
- Changed: To give such a store another zone (#3280), set `timezone` in Hermes' `config.yaml` and restart everything of
  Hermes that runs, the gateway too. A gateway that was started with another `timezone` can hand the old one to its cron
  jobs; each of them then moves the store back, and every move costs a rebuild. After a change the rollups are built
  again, for about one model call for each day, week and month with content. Set `LCM_LOCAL_DAYS=false` for UTC days. A
  laptop that travels does not change its store.
- Changed: Stores that exist already, or that something else fills before Hermes opens them, count in UTC days (#3280),
  unless they hold no messages and never had rollups on. `LCM_LOCAL_DAYS=true` or `false` means the same as before on
  every store. The unlocked `/lcm rollups` has one more line that says how to use your own days there.
