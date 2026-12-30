- Fix: after an emergency cut had joined a summary to a picture or voice message, a restart could store both again as
  the person's words. LCM-X now recognises the saved message by its id and its exact text, and stores any new words.
  With `LCM_HOST_MESSAGE_UID=off` it does so only if the cut left out no message that the summary doesn't cover (#4013).
