- New: `lcm_recent` gives a day's own words in its first answer. For the part of a day that no summary covers yet it named only
  message ids and a second call; now that part stands in `messages`, with time and role, as far as the answer's 20,000 characters
  allow. Tool calls stand by name, tool outputs as a count. What did not fit is counted, and `load_rest` still names the call that
  reads it. Summaries, rollups and days that are fully covered read as before (Refs #3280).
