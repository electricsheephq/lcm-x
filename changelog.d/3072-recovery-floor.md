- Fix: When forced overflow assembly would lose the newest user turn, recovery
  can return that turn or its existing over-budget note and report a recovery
  shortfall. Estimated host overhead can consume at most half the assembly cap
  during forced recovery (#3072).
