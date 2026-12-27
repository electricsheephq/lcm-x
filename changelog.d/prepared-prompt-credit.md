- Fix: background preparation now counts a tool result at the size you still have in the prompt. After a compaction
  had replaced large results with short marks, preparation could stop too soon and leave you waiting for summaries
  at the next compaction. A result still shown in full counts in full, even when stored in a file.
  With both preparations and a depth target, due merges can use the calls left as soon as the new summaries
  free enough room, without waiting for another turn.
