- Fix: a chat goes on compacting after a compaction was stopped or cut off, also when its summaries cover a message that LCM
  had stored late (Refs #1162). The list and the store then hold the same messages in a different order, and the next
  compaction didn't recognise them: it stopped, or summarised everything again.
  With `LCM_HOST_MESSAGE_UID=on` nothing changes.
