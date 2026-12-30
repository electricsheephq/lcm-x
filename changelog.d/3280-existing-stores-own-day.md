- Changed: Existing stores now use your time zone. "Yesterday" is your yesterday from the first question after the
  update. LCM-X refreshes up to 45 day, week and month texts in the background. Older days are refreshed when you ask.
  UTC stores need no move. If you have set `LCM_LOCAL_DAYS` or `LCM_ROLLUP_FROM_FIRST_LEVEL`, your choice still applies.
  Restart every Hermes process for this profile after updating. `/lcm rollups` shows the progress.
