- New: A summary that `lcm_recall` finds says when its messages were written (`event_time_start`, `event_time_end`),
  not only when LCM-X stored them. That matters for chats that are older than the install: LCM-X stores them all on
  one day. `recall_summary_event_time` is on by default now; `LCM_RECALL_SUMMARY_EVENT_TIME=false` leaves the two
  fields out (#2351).
