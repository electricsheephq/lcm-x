- Fix: shortening a tool result alone no longer uses up the warning about messages leaving the prompt. After summaries
  cover those messages, a new cut can warn again. Hermes v1.1.0 asks for the warning at the next automatic compaction.
  `/lcm doctor` and `/lcm status` now flag three passes in a row without a summary and show when a hold ends.
