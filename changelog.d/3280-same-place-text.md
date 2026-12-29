- New: asked in a messenger or another app, "What did we do yesterday?" also works after `/new`. `lcm_recent` brings the earlier
  sessions of the same conversation, and only those that LCM-X saw begin there. Sessions from before this version are left out,
  except the last one, and the answer says so. After a chat was handed over from the computer into a group and `/new` was sent
  there, the group no longer sees the summaries of the time at the computer. `LCM_RECENT_OTHER_CHATS=false` brings the old
  answer back (#3280).
