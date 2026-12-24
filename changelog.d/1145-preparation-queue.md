- Fix: At most 64 chats wait for background preparation (#1145, off by default). When more end a turn while the
  worker is busy, the one that has waited longest is dropped, and its next turn queues it again; `lcm_status`
  counts it as `jobs_dropped`.
