- Fix: after an emergency cut had joined a summary to a picture or voice message, a restart could store both again as
  the person's words. LCM-X now recognises the saved message by its id and its exact text, and stores any new words.
  A copy is still stored if Hermes gave the message no id or no time, and with `LCM_HOST_MESSAGE_UID=off` if the cut
  left out a message that the summary doesn't cover (#4013).
