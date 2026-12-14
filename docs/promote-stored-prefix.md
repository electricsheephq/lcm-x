# Validate prepared leaves before the visible window

A prepared slice entirely before the first visible message can advance the stored summary frontier without consuming a live row. Matching still requires exact source IDs, tool boundaries and transaction-time validation.

See [configuration](../README.md#configuration) and the regression cases in [the test suite](../tests/test_787_slice1_background_leaf_prep.py).
