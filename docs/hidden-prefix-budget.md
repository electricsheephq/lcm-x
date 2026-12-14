# Bound stored prefixes before a large live group

When the stored range begins with hidden messages, the original chunk budget applies before the first live group. Whole first tool groups and explicit recovery retries can still exceed the target.

See [configuration](../README.md#configuration) and the regression cases in [the test suite](../tests/test_issue_581_582_store_complete_survival.py).
