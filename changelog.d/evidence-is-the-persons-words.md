- Fix: `lcm_evidence_pack`, `lcm_compile_evidence` and `lcm_compute` no longer take LCM-X's own summary in front of a
  stored message for the person's words. A quote from it is refused with a reason, and nothing is calculated from it.
  This also holds for references from `lcm_recall` and for those an agent still has from an older version.
- Fix: `lcm_retrieve` (off by default) now finds the person's words behind such a summary. Before, it took no evidence
  from such a message when it was opened without an offset, or when the summary was longer than 2,400 characters.
