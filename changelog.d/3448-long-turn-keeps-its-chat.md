- Fix: one long turn with many large tool results often ended the whole chat when the summary service failed (#3448).
  Hermes allows three compactions in one turn and closes the chat when the model refuses a request after that. While no
  summary could be written, those three made too little room. From the second such compaction of a turn on, the oldest
  finished tool steps now leave the request until it is below the threshold. Your question and the newest step stay. The
  model no longer sees the older steps in that turn; they stay stored, and search finds them. They get their summary in a
  later compaction, once the service works again and the chat is over the threshold. With a working service this also
  happens in the rare turn whose compactions find nothing they may summarise yet. A chat whose fixed part takes about
  half of the window can still close.
