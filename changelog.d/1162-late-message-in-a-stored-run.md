- Fix: a chat no longer pays twice for summaries it already has when a message was stored late (Refs #1162). When a
  compaction was stopped or cut off after its summaries were stored, the next one finds them and takes the summarised
  messages out of the list. One message that LCM had stored after later ones kept it from finding them, and the whole run was
  summarised again. The late message now stays in the list, and the others go.
  With `LCM_HOST_MESSAGE_UID=on` nothing changes.
