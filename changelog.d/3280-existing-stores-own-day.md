- Changed: Existing stores now use your time zone. "Yesterday" is your yesterday from the first question after the
  update. The automatic batch covers up to 45 texts, including the newest days across chats and their weeks and months.
  Older weeks and months may tell you less until you ask, and the answer says when it is incomplete. A month question
  requests all its waiting days in the chats it reads, including finished chats. Messages and conversation summaries stay.
  A new day text replaces the old one, and days without messages in your time zone lose their old text.
  UTC stores need no move. If you have set `LCM_LOCAL_DAYS` or `LCM_ROLLUP_FROM_FIRST_LEVEL`, your choice still applies.
  Restart every Hermes process for this profile after updating. An older process left running can make the same texts
  be written again every 24 hours. Going back to v0.34.2 rebuilds every period. To return to UTC days with the bounded
  batch, set `LCM_LOCAL_DAYS=false` on this version. `/lcm rollups` shows the progress.
  Such a store also gets the sentence of about 180 characters in the prompt that tells the agent to ask `lcm_recent` first
  when a question is about a day, as new stores have it (#3954). A running chat gets it when Hermes builds its prompt anew.
