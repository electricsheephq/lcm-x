- Fix: In stores that keep the older way of building rollups, closed weeks and months no longer wait for the next
  session start. After a compaction the background passes went on only while days were left, so a slow summary model,
  or more waiting weeks than one pass builds, left the weeks behind. Now weeks and months ask for the next pass too.
  A store with many old weeks waiting builds them after its next compactions, once: about 20 summary calls in a row,
  and more with a slow model, because the limit of 24 calls in 10 minutes does not brake a model that needs more than
  about 30 seconds a call.
- Fix: A week, month or day that the summary model can't finish no longer costs the days after it. Two failed calls
  pause the model for five minutes, but the failures stayed counted after the pause, and each later day then got one
  call instead of two. A slow model that writes a day only with its second, shorter call wrote no more days until
  a first call worked or Hermes was restarted. Now every day, week or month that is tried gets both of its calls,
  unless the provider can't serve the model or the limit of calls is reached. If a call gets no answer and nothing is
  stored, the work after this compaction ends, and the next compaction goes on with it.
