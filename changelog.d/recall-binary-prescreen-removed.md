- Removed: `LCM_EMBEDDING_BINARY_PRESCREEN` (sign bits beside full-size vectors, for a faster but approximate search
  by meaning). An index that was built with it stays in use and nothing is embedded again; before going back to
  v0.35.0 or older, set it again. For a small, fast index there is `LCM_EMBEDDING_STORAGE_DTYPE=int8`.
