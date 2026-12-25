- Fix: a chat whose prompt is full keeps getting its summaries (Refs #2854). With a very large system prompt and many tools, or in a
  small context window, LCM-X takes the oldest messages out of the prompt when it no longer fits, also those that no summary
  covers yet. If only the summaries and the newest messages were left then, later compactions stopped with "selected leaf
  chunk lacks raw store lineage", although every message was stored. Such a chat could write no summary any more, and hundreds of
  messages could be missing from the agent's view. Now the next compaction summarises them. These chats wait longer than before,
  because they stopped waiting only when they stopped summarising. A second `/compress` right after the first now says "no
  eligible raw backlog outside fresh tail" instead of that reason.
