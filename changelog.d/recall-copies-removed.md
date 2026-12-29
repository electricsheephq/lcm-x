- Removed: `LCM_RECALL_HIDE_COPIES` (grouping of marked copies in `lcm_recall`). It gave no better answers, and a
  page could lose a message and take up to a second longer. Copies of one message with the same host time are still
  shown as one hit.
