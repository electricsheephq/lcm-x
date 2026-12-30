- Removed: evidence before an answer, which put stored messages in front of the agent before it replied, with the settings
  `LCM_PREANSWER_EVIDENCE_ENABLED`, `LCM_PREANSWER_EVIDENCE_MODE`, `LCM_SELECTIVE_COMPILER_ENABLED` and
  `LCM_SELECTIVE_COMPILER_MODEL`. It was off by default. In October 2026 it had helped with direct questions about long
  histories (89 instead of 79 of 100 answers right). In December 2026, with 80 messages as people write them that needed an
  older fact, the right message stood in the evidence 0 times in the usual mode and 2 times in the other, so it can't be on
  for everybody (Refs #1111). The agent's own tools stay: `lcm_recall`, `lcm_evidence_pack`, `lcm_compile_evidence`,
  `lcm_compute`. Messages that carry such evidence stay in their chats as they are.
