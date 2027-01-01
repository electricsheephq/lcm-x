- Fix: a message with a picture or sound was stored a second time when Hermes gave it back as text. It is now stored once,
  and background summaries that cover it are used instead of thrown away. A picture or sound whose path Hermes does not write into the message (a picture from an
  editor over ACP or from a terminal chat on a gateway's agent, a sound through the API) is stored as before (#2989, #3907).
- Fix: messages that quote one of LCM-X's own file marks are told apart again. LCM-X read such a
  message as the file itself, so different messages with the same quote counted as one, and after a restart or a session
  split some of them could leave the chat without a summary; the stored rows were never deleted. Only a mark that stands
  alone is read as its file now (#2989, #3907).
