- New: asked in a messenger or another app, "What did we do yesterday?" also works after `/new`. `lcm_recent` brings the earlier
  sessions of the same conversation, and only those that LCM-X saw begin there. Sessions from before this version are left out,
  except the last one of a direct chat or of a client of the API server, and the answer says so. In a group or channel,
  a session is shown only if all of it was said there. `LCM_RECENT_OTHER_CHATS=false` leaves only the last finished session,
  and it has to pass the same proof (#3280).
