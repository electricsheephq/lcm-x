- Fix: a chat no longer stops compacting after you write a short text such as "continue" twice (#1555). It happened when
  LCM-X had kept the earlier copy in view after its summary: every later pass paid for a summary and then refused it with
  "source coverage is not contiguous", while the chat kept growing. A chat that is stuck this way compacts again after the
  update. If it holds very many messages that are already summarised, the next pass stops before the paid call instead and
  `/lcm status` says so: run `/lcm doctor repair stuck-window apply` once.
