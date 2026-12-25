- Fix: The doctor no longer calls a healthy word index broken because another chat stored a message while it was
  counting. That holds for `/lcm doctor`, the agent's `lcm_doctor` and the daily check in the background, which kept its
  false finding in the store until its next good check (#3941).
