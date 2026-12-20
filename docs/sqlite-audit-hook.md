# SQLite audit hook

LCM-X adds its first SQLite audit hook when it first takes its own locks on a
store in WAL mode. If no store reaches that step, LCM-X adds no hook.

## Why it exists

SQLite's ordinary file locks belong to the process. A direct read of the
database or its shared-memory file can drop those locks when it closes the
file. Another process can then remove the write-ahead log while LCM-X is still
using it, damaging the store (#3534). LCM-X also holds locks on its SQLite
file handles to prevent that.

If someone restores a backup over an open database, LCM-X's lock can keep
SQLite from resetting the old shared-memory index for the new file. Before
SQLite opens the replacement, the hook lets go of LCM-X's locks on the old
store. The hook sees the approximately 90 SQLite open sites in LCM-X and also
sees opens by other code in Hermes, such as a backup tool or another plugin.

## What runs and when

Python calls the hook for every audit event. It returns after one comparison
for events other than `sqlite3.connect`. For a connect it walks the list of
checks. Each check takes the filename after stripping trailing separators and
dot components, normalizes it to Unicode NFC, and ignores case when comparing
it with the opening names and resolved file names of that copy's locked stores
and with the names that copy has registered before opening its own stores.
Other names cause no filesystem calls, locking, or logging in the check.
For a matching name, the check resolves the path and uses up to two `stat`
calls to identify the database and its shared-memory file. If it finds a
replacement, it releases LCM-X's own locks on the old store.

A copy's check and file records last from its first store lock until its last
store releases those locks, normally when the engine shuts down. While no store
of this copy holds locks, this copy's check is off the list. Adding or removing
a check also prunes dead references. After a runtime disable, an
engine that running agents still use keeps the store open until it shuts down
or Hermes restarts.

Python cannot remove an audit hook. A hook installed by this version stays
until the process ends and has no reference to LCM-X's modules. Its check
list lives in the private `sys.modules["_lcm_x_sqlite_audit"]` registry, and
a reload reuses it. An in-place update from 0.33.1 or an older version that
installed the hook adopts the previous list and refusal flag, removes both
from `sqlite3`, and reuses the already-installed hook. Older copies keep their
checks until they release their locks or Hermes restarts. Versions that never
remove checks can leave them registered after release. The older hook retains
its original module globals until Hermes restarts.

If Python does not add the hook, for example because an audit policy refuses
new hooks, or its setup fails, LCM-X takes none of these extra locks in that
process until Hermes restarts. The stores still open and work as they did
before #3534.

## Shared stores and links

When two processes or profiles share a store, each process locks only its own
handles. The hook never touches another process's locks. Two copies of LCM-X
in one process share one hook, and each checks only its own locks.

LCM-X checks its own openings under any filename it is configured with,
including the first opening through a link. If a backup replaces a locked
store and other code then opens it through a link whose filename LCM-X does
not use, LCM-X's locks on the old files stay in place and the opening can
damage the store.
