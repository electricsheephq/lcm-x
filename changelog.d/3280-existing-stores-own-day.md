- Changed: A store that exists already now counts its days in your time zone, too (#3280). It moves there by itself, once,
  when this release first opens it, and "yesterday" is your yesterday from the first question on. The price is at most 45
  model-written texts by itself (days, weeks and months), older days only when somebody asks for them. The way back is
  `LCM_LOCAL_DAYS=false`. Nothing moves if you have set `LCM_LOCAL_DAYS` or `LCM_ROLLUP_FROM_FIRST_LEVEL`. In UTC only the
  way of building changes. `/lcm rollups` shows how far the move is.
- Changed: Restart everything of Hermes after this update, also `hermes serve` and open terminals (#3280). A process that
  still runs an older release moves the day texts back to UTC days; they then come back at the earliest 24 hours after the
  last move. Until then `lcm_recent` answers in your days from summaries, and the log says why.
