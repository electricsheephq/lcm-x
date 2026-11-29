- Eligible automatic pre-API compaction passes return the original host context with status `deadline_yield` when ingest exhausts
  the foreground budget. Ingest stays committed, and automatic passes at the survival ceiling still fit. The budget reserves
  time before the effective Hermes idle limit, read the way Hermes resolves it (#2924).
  Every pass that ingests logs the restart walk's seconds and reruns on its `LCM compaction stop:` line (`walk=`, `reruns=`).
  Minimum host capability for the yield: a Hermes that tags pre-API compression dispatches (`trigger_source` `pre_api`, with
  its attempt generation), as upstream Hermes does from `63f68522` (2026-11-07). There a yield spends that compression attempt,
  and Hermes's preflight gate then stops further pre-API passes for the turn. On an older host, including every Hermes revision
  CI pins today, no pass is eligible and behaviour equals the base; only the idle cap and the walk fields apply.
