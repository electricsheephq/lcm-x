- Fix: `/lcm doctor repair stuck-window apply` also frees a stuck chat that was continued in another session, when that
  session holds an edited copy of one of its messages (#4073). The repair happens at the next compaction. LCM-X needs
  proof which stored row belongs to each message. Until now the copy in the other session spoiled that proof, and the chat
  stayed stuck. Now only copies in the chat itself and in the chats it came from count against it. If Hermes' `state.db`
  can't be read at that moment, nothing is changed and LCM-X tries again at the next compaction, up to three times.
  Without `apply` the command only shows what it found.
