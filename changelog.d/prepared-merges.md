- New: with background preparation on, summary merges can be prepared between turns and published without a foreground
  model call, behind `LCM_BACKGROUND_MERGE_PREP_ENABLED` (off by default); with it on, a pass publishes its prepared
  leaves, then its prepared merges, before it chooses its order (Refs #3239, #3240; #3245, #3246, #3247).
- Changed: a refused prepared leaf logs counts-only detail on its unmapped host rows (Refs #3241; #3244).
