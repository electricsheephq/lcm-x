- Fix: `lcm_evidence_pack`, `lcm_compile_evidence` and `lcm_compute` no longer take LCM-X's own summary in front of a
  stored message for the person's words. A quote from it is refused with a reason, and nothing is calculated from it.
  This also holds for references from `lcm_recall`, for those an agent still has from an older version, and for the stub of
  a large message stored as a file. A message that is only a summary, or a proven copy, is reported as missing.
- Fix: `lcm_compile_evidence` with `mode="auto"` counts something once if its message is stored a second time behind such
  a summary. Before, it gave no number.
- Fix: `lcm_retrieve` (off by default) now finds the person's words behind such a summary. Before, it took no evidence
  from such a message when it was opened without an offset, or when the summary was longer than 2,400 characters.
