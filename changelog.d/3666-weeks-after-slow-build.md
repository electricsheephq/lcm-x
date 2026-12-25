- Fix: In stores that keep the older way of building rollups, closed weeks and months no longer wait for the next
  session start. After a compaction the background passes went on only while days were left, so a slow summary model,
  or more waiting weeks than one pass builds, left the weeks behind. Now weeks and months ask for the next pass too.
  A store with many old weeks waiting builds them after its next compactions, once: about 20 summary calls in a row,
  and more with a slow model, because the limit of 24 calls in 10 minutes does not brake a model that needs more than
  about 30 seconds a call.
- Fix: A week or month that the summary model can't finish no longer costs the days after it. Two failed calls paused the
  model for days, weeks and months together, and from then on each day got one call instead of two. A slow model that
  writes a day only with its second call then wrote no more days. Now failures of weeks and months pause only weeks
  and months.
