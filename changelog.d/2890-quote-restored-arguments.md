- Fix: a tool call that writes a file as line-wrapped base64 (4,096 characters or more) is recognised again in the chat
  (#2890, #2550). LCM-X put the line breaks back into the stored call's arguments unquoted, so the stored call and the one
  in the chat did not look the same. A `/compress` could then take the call and its result out of the prompt without a
  summary, and after a restart or a busy session end messages could be stored a second time. Calls stored before the update
  are recognised too; second copies that are already in the store stay there.
