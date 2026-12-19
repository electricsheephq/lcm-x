- Fix: Forced overflow recovery keeps the newest user turn or its existing
  over-budget note when the host counts the prompt far above LCM-X's own count.
  Recovery caps reserve at most half the assembly cap for estimated host
  overhead, preventing empty transcripts in this case (#3072).
