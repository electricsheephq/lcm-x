- Fix: Forced overflow recovery recognizes a preserved objective carried over
  from an earlier assembly. It reports a recovery shortfall when assembly loses
  the newest user turn, including when its over-budget note fits. Estimated host
  overhead can consume at most half the assembly cap during forced recovery
  (#3072).
