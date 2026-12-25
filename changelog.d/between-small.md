- Fix: in a search across several stores, a copy whose own search was cut off now says so in its entry (`status: "incomplete"` and
  the sentence of `incomplete`). Before, it stood there as "ok" with no hits and read like "nothing found".
- Fix: `lcm_grep` no longer names `history` as the default of `content_scope`. A model that sent this value only because it was the
  declared default missed the search in saved tool outputs of other chats. `content_scope='history'` still searches only the history.
- Fix: when a store keeps the vectors of another local embedding model, `lcm_doctor` and `/lcm doctor` say so and name
  the settings that help. Before, they said "failing" and named a command that is refused there.
