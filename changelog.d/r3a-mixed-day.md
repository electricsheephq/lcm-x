- For a day that already has content, `lcm_recent` counts a row as a replay of
  that day when its trusted host time falls in the day and it was stored at
  least five minutes (300 seconds) after the day ended. A replay stored less
  than five minutes into the next day is listed only on its stored day if the
  event day already has content. A live row seen before midnight and stored
  more than five minutes after midnight (a long turn) is listed on both days.
  Days whose replay check reaches the deadline retain the content found and
  report uncertain coverage.
