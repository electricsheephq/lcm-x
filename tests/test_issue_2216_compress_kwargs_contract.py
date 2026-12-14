"""#2216: the host passes compress() only the keyword arguments its signature names."""

import inspect

from hermes_lcm.engine import LCMEngine


def test_host_drops_fresh_summary_and_memory_context():
    # Hermes filters compress() kwargs by inspect.signature, which follows @wraps(CompactionMixin.compress) on
    # LCMEngine.compress. To accept fresh_summary or memory_context, change CompactionMixin.compress (it raises
    # TypeError on unknown keywords), the @wraps and this test together; removing the @wraps alone breaks compaction.
    parameters = inspect.signature(LCMEngine.compress).parameters
    assert not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    assert not {"fresh_summary", "memory_context"} & set(parameters)
