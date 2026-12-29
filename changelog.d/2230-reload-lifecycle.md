- Fix: a plugin reload or host unload now replaces the previous generation's exit hook, maintenance schedulers,
  leaf-prep worker and idle SQLite store instead of stacking a second set, and a reload keeps the constructed local
  embedding model.
