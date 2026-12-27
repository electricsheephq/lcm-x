- Fix: in `lcm_recent` each message counts for one day (#3333). A message sent on Monday and stored on Tuesday stands beside
  Monday's text in its own words and is no longer told as Tuesday's news; one that Hermes only stored again later is no
  news of that later day, and it no longer keeps a week or month from its stored text. A summary that also holds other
  days' messages is not shown for a day: the day's own messages stand there instead. No text is written anew because a
  message came late.
- Changed: the person's own words in messages beside a text get some room of their own, also on older days of a longer period.
- Changed: a stored text that holds another day's messages is not served and is written anew when you ask for its day
  (one to three requests for the day, one or two each for its week and month). This also happens once to each day text
  from v0.34 and v0.35 that shares a summary with another day; a chat whose summaries cross every midnight gets its month
  back after about 15 passes of the background worker. Stores that build their texts the older way keep them.
- Changed: the text of a day that shares a summary with another day is made of up to 48,000 tokens (twice
  `LCM_LEAF_CHUNK_TOKENS`) in one request, so the background worker needs more minutes for it. If the model
  refuses this, each of the two nights gets a request of its own first, no longer than 24,000 tokens.
