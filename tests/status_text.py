"""Compare whole status texts without the fields that are read from the environment at render time (#3455)."""

import re

# database_size is the main file's st_size, which a WAL checkpoint between two renders can change.
# plugin_git_dirty comes from a git subprocess with a time limit, so one render can miss its answer.
_VOLATILE = re.compile(r"(?m)^(database_size|plugin_git_dirty): (?!missing$).*$")


def stable_status(text: str) -> str:
    """The status text with each volatile value replaced. A missing database stays visible."""
    return _VOLATILE.sub(r"\1: <volatile>", text)
