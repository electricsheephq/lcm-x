- Fix: with `LCM_EMBEDDING_PRIVACY_ENABLED=true` and `LCM_RERANK_ENABLED=true`, a single rerank candidate refused by the
  embedding privacy residual detector (for example two commit IDs on consecutive lines) no longer fails the whole
  `lcm_recall` call. No rerank request is sent to Voyage. The rerank stage keeps the incoming order and reports
  the status `skipped: privacy-withheld candidate (N of M)`. A refused query, a policy revision mismatch and the
  dispatch-time check still fail the call (#3122).
