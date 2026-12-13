- Fix: a chat no longer stops compacting after you write a short text such as "continue" twice (#1555). It happened when
  LCM-X had kept the earlier copy in view after its summary: the next passes paid for a summary and then refused it with
  "source coverage is not contiguous", in some chats for good. A chat that is stuck this way compacts again after the
  update. If it holds very many messages that are already summarised, one step is left: `/lcm status` shows "compaction
  stuck", and `/lcm doctor repair stuck-window apply`, run once, frees the chat.
