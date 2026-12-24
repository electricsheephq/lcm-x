# Store hint replay

The replay tests whether one line about topics in the store would have pointed to
the answer and whether it would have spoken usefully on ordinary turns. Strict
and wide each name up to three topics from 3–200 eligible messages. Both require
the newest match to be more than 24 hours old. For words and pairs, strict
requires 80% of at least five matches within a sliding 72-hour window and wide
requires 60%. Identifiers and quoted phrases use just the age and count bounds.
Numbers, dates and versions are excluded. Both rules pass through the same four
bars, and strict is proposed if both pass. The prompt proxy uses the turn's own
session, a newest-first whole-message tail within 160,000 stored token estimates,
and summaries available before the turn. It removes already-visible topics from
the named line. The original provider prompt and model response cannot be recovered
by this replay.

Use a closed, standalone snapshot outside any live profile. Run from the repository
root with Python 3.11+ and the local bench dependencies installed. Keep the store,
cases, outputs and isolated home private. Create the parent work directory and
home before running. The case TSV has columns `turn` and `answer` (message store IDs)
and accepts that header.

```bash
export HOME="$work/home" HERMES_HOME="$work/home"
python -m bench.instruments.store_hint_replay.run draw --store "$snapshot" --cases "$cases" --out "$work/replay"
python -m bench.instruments.store_hint_replay.run run --store "$snapshot" --out "$work/replay"
python -m bench.instruments.store_hint_replay.run view --out "$work/replay"
(umask 077; python -m bench.instruments.store_hint_replay.run sheet --out "$work/replay" > "$work/marks.tsv")
# Use the private view to fill each row of marks.tsv with useful or noise.
python -m bench.instruments.store_hint_replay.run read --out "$work/replay" --marks "$work/marks.tsv"
```

Eva's helper marks each line using `private-view.txt`, which shows the topics,
counts and dates for each turn and rule. The view and `private-store.sqlite3`
are mode 600 and must stay on the machine. Keep the case and prefix lists local
too. The public records and sheet contain only IDs, counts, times, hashes and
fixed labels or marks. They can leave the machine with the table. The output
validator refuses the private view.

The sheet has one row for each speaking ordinary turn and rule. A turn can
receive different marks for strict and wide. Omit `--marks` to see the other bars
while marking. Fill the whole sheet. A rule needs at least five marked lines for
bar 3 to be readable.

Set `draw --marks-list PATH` before drawing to supply a text file with one literal
prefix per line for host, agent or scheduled messages. The default `turn-marks.txt`
contains the product's prefix for a system message. Host notes need no entry, they are cut off first. Draw strips host
notes, matches prefixes case-insensitively after leading whitespace, and records the file's
SHA-256 and the count per list position. The fixed seed shuffles foreground user
rows after excluding cases, the next person message in each case's session, byte-equal
case text, head copies and marked rows. Imported turns leave all bars, including
when listed as cases. Draw replaces imported ordinary turns and those with no
boundary or query terms until it has 200 or exhausts the pool. Draw a new set of
turns when upgrading from a run made before Amendment 3.

The boundary uses the immediately preceding store ID and the turn's trusted
host time or save time. It excludes the turn row, later IDs and rows saved at or
after the turn. For known imports, availability comes from the importer receipt
and the displayed date from the original message time. Cases whose answers are
LCM-X tool results, unmatched tool results, rows that hold only the stub of a text
stored outside, helper or side rows, or hidden copies leave bar 1. A recent answer stays eligible for bar 1. Replay checks the private copy's
word index against its stored messages before counting. Snapshot history depends on recorded import times,
tool calls and session provenance.

Ties keep candidate order. Pair distance uses the content words in the message.
The reader also prints the original rule and both rules with a lower floor of
three, ages of six hours and three days, a seven-day window, limits of 50 and
1,000, and the rebuilt-prompt proxy. The judged calls share candidate queries.
Side readings reuse the same cursors and read farther only when they need more
rows. The combined judged call has a 500 ms limit and reports unknown when cut
short. An ordinary timeout is charged against bar 2 as a turn that cannot be
credited as silent. Timeouts count as slow in bar 4. More than 2% timeouts make
the result unreadable. The time bar measures extraction through the judged
result for each judged turn. Copying, drawing, snapshot setup and the side
readings are outside that measurement.

Use `build --rows 600000 --store "$work/generated.sqlite3"` to generate a scale
fixture with both clustered and scattered matches. The 15 generated case turns
are IDs 6 through 20 with answer ID 1. Add `--host-notes start` or `--host-notes end`
to insert a host note in every third foreground user message. Add `--structured`
to store every third message as JSON text parts. Budget for
the input, one additional full SQLite copy, and small result files. Draw and run
each scan the input. Run also copies the database and evaluates the sensitivity
readings. On a generated snapshot, allow up to a few minutes for the copy and replay, depending on size, matches and disk load. New output directories
and file creation are exclusive, so retries use a fresh directory.

If `run` stops with "word index is incomplete or inconsistent", rebuild the index on your own
copy of the snapshot, never on a live store: `INSERT INTO messages_fts(messages_fts) VALUES('rebuild')`.
Close the copy, then start again with `draw` and a fresh output directory.
