- Fix: with message IDs set to `on`, restarting after an edit in a continued chat could store
  the messages after the edit again. LCM-X now recognizes the new chat’s own copies. A chat
  saved by an older version can still repeat those messages on the first restart after updating.
