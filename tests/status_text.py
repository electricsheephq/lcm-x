"""Compare whole status texts without the fields that are read from the environment at render time (#3455)."""

import re

# database_size is the main file's st_size, which a WAL checkpoint between two renders can change.
# plugin_git_dirty comes from a git subprocess with a time limit, so one render can miss its answer.
# wal_size can shrink when a WAL checkpoint truncates the file between renders.
# plugin_git_commit comes from git rev-parse, which can time out on either render.
# plugin_git_branch comes from a separate git rev-parse, which can also time out.
# embedding_incremental_last_pass changes when the background pass ends between two reads.
_VOLATILE = re.compile(
    r"(?m)^(database_size|wal_size|plugin_git_dirty|plugin_git_commit|plugin_git_branch|embedding_incremental_last_pass): (?!missing$).*$"
)


def stable_status(text: str) -> str:
    """The status text with each volatile value replaced. A missing database stays visible."""
    return _VOLATILE.sub(r"\1: <volatile>", text)
