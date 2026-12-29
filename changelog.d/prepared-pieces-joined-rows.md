- Fix: a message sent into a chat with `hermes send`, or a question that got no answer, no longer makes most of the
  summaries prepared in the background useless. Hermes joins such a message with the one beside it, LCM-X stores them one by
  one, and the compaction refused every prepared summary over that place and wrote it again while you waited. It now accepts
  a joined message when all its parts are stored word for word and summarised. A prepared piece also ends in front of
  such messages where it can. Without Hermes' message ids (`LCM_HOST_MESSAGE_UID=off`) only the place where a piece ends
  changes. After `/undo` prepared summaries are still refused.
