- Fix: before the first message in a second profile, `/lcm status` and `/lcm doctor` show counts from
  that profile even after Hermes has shut down normally. In a shared chat, the only count the doctor
  shows is the total number of messages (#2125, thanks @ReqX).
