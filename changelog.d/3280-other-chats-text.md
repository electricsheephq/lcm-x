- New: asked at the computer (command line, Desktop), "What did we do yesterday?" also works in a new chat. `lcm_recent` brings
  the day, week or month from the other local chats: day texts or summaries, then the messages these do not cover. It no longer
  calls a day empty on which one of them holds messages. Such an answer can now have up to 20,000 characters, about 5,000
  tokens in English, where a new chat got a few hundred characters before. Asked in a messenger or any other app, by another
  agent or by a kanban worker, the answer stays as it was. `LCM_RECENT_OTHER_CHATS=false` brings the old answer back (#3280).
