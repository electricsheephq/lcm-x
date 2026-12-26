# Attach compaction outcome fields to stop records

The foreground budget stop record exposes four Python logging attributes: `lcm_trigger`, `lcm_summary_timeouts` (typed TimeoutError attempts), `lcm_leaves` and `lcm_stop_reason`. A timeout count may be positive after a successful retry. The formatted message is unchanged.

See [configuration](../README.md#configuration) and the regression cases in [the test suite](../tests/test_issue_605_foreground_budget.py).
