- Fix: after the agent wrote a file as line-wrapped base64 (4,096 characters or more), a `/compress` could take that call
  and its result out of the prompt without a summary (#2890). LCM-X compared the call it had stored with the one in the chat
  and did not recognise it, because the line breaks went back into the call's arguments unquoted. Chats stored before the
  update are recognised too. Both messages were always in the store.
