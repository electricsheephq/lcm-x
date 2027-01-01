- Fix: with a slow summary model, a chat whose messages come more than an hour apart is compacted again. Hermes gives such
  a chat a new engine for each message, and that engine did not know how slow the model is: nearly every compaction waited
  for a merge that could not finish and wrote no summary. The model's pace in a chat is now kept as long as Hermes runs.
