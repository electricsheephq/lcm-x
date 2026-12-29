- Fix: in a search across several stores, a copy whose own search was cut off now says so in its entry (`status: "incomplete"` and
  the sentence of `incomplete`). Before, it stood there as "ok" with no hits and read like "nothing found".
- Fix: `lcm_grep` no longer names `history` as the default of `content_scope`. A model that sent this value only because it was the
  declared default missed the search in saved tool outputs of other chats. `content_scope='history'` still searches only the history.
- Fix: when a store keeps the vectors of another local embedding model, `lcm_doctor` and `/lcm doctor` say so and name
  the settings that help. Before, they said "failing" and named a command that is refused there.
- Fix: the note that the package for search by meaning is missing no longer says "English only" and "about 120 MB" to a person who
  chose another local model. It names that model, and it also comes after a question in non-Latin letters then.
- Fix: with session delivery (`LCM_RECALL_DELIVERY_UNIT=session`), the description of `lcm_recall` also tells the agent what
  `incomplete` means and that saved tool outputs are searched by `lcm_grep`.
- Fix: a search between two dates no longer moves what you said yesterday to the end because the assistant repeated it word for word
  today. A message counts as still in the agent's view only when it came from the same speaker.
- Fix: `lcm_grep` over other chats also looks into saved tool outputs when a message holds only one of several Chinese, Japanese or
  Korean words of the search. Before, that one word counted as "found". Such a file still has to hold the words as typed.
- Fix: in a summary that is one long paragraph, `lcm_recall` also shows words that stand on both sides of its 300th character
  together. Before, it showed the beginning, with only one of them.
- Fix: an earlier `lcm_grep` answer that found nothing no longer takes the last place on a page because the names of its fields
  (`session_scope`, `limit`) match the words of the search.
