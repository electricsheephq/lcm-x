- Fix: In a shared chat, `lcm_recent` leaves out a summary when it cannot trace the session through compactions.
  Messages from the chat stay visible. In a one-person chat, a summary based on messages with a blank conversation
  ID now counts when reporting days left out (#4067, #4069).
