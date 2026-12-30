- Changed: LCM-X now prepares summaries between turns so you can spend less time waiting when a long chat fills up.
  In 146 replayed chats, simulated waiting fell from 19.97 to 6.52 hours in total. The summary model received 20% more
  text (52.4 million input tokens, up from 43.6 million), including work some chats never used. This can cost more.
  Preparation stays off by default if Hermes allows only one compression request at a time or if the summary model
  or a fallback has a local, private or unknown address. This includes hosted providers redirected to a local server.
  Switching models rechecks the route, including container and home network names. Turning either step off restores
  the 24,000-token default and disables the default depth target. Explicit piece sizes also apply in the foreground.
  Assisted passes keep going when the next turn would immediately compact again or a cut would hide raw messages.
  Check `/lcm status` for the reason. To turn preparation off, set `LCM_BACKGROUND_LEAF_PREP_ENABLED=false` and
  restart Hermes. Typing `/compress` with or without a topic keeps the usual leaf budget (#787, #4026).
