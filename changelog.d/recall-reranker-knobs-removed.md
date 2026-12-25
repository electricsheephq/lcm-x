- Removed: `LCM_RERANK_WINDOW_LIMIT` and `LCM_RERANK_MARGIN` (a smaller window for the reranker, and a lead it
  needed before it could change the first hit). `LCM_RERANK_ENABLED` works as before and uses the reranker's order
  as it is.
