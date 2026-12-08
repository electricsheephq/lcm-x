- Fix: Manual chunk backfill checks the operation budget between predecessor
  recovery pages. With request fill enabled, a dry run previews the same
  whole-message selection as apply, and apply reports the batches it builds
  under `outer_batches`.

  Refs #3293
