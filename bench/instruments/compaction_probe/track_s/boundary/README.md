# Track S day-boundary cell

Run from the checkout root with the bench test dependencies. Set the output
folder to a path outside the checkout.

```bash
BOUNDARY_OUT=/path/to/output-dir
python -B -m bench.instruments.compaction_probe.track_s.boundary.cell --out "$BOUNDARY_OUT"
```

The cell uses one session per store and build, the product's ingest,
compaction and tool dispatch, and a synthetic store clock. Summaries are
scripted locally. Compacted recall uses the bench's offline Voyage transport
to exercise the summary index. The stores are temporary and the two reports
are overwritten on each run. `--seed` selects the deployment IDs.

| Arm | Day interpretation | Tools |
| --- | --- | --- |
| U | UTC date | `lcm_recent`, `lcm_grep`, `lcm_recall` |
| L | Local date as inclusive zoned bounds | `lcm_grep`, `lcm_recall` |
| S | `LCM_LOCAL_DAYS` on, in the fixture's zone (issue #3280) | `lcm_recent` |

The cell guards against time-zone configuration fields that would require
an arm S design decision. It exempts only `summary_time_zone`: alone it
formats summary stamps, the coverage line and the date audit, and only
`LCM_LOCAL_DAYS` makes it set day boundaries. Arm S reads `lcm_recent` after
the U reads, with `LCM_LOCAL_DAYS` on and the rollups rebuilt in the fixture's
zone. Its replay cells are reported and not scored. Setting
`LCM_SUMMARY_TIME_ZONE`, `LCM_SUMMARY_INPUT_STAMPS` or
`LCM_SUMMARY_COVERAGE_LINE` can change a normal run. The JSON and Markdown
reports record the three values passed to the engines.
The tests compare an unset zone with `Asia/Tokyo` at defaults and with stamps
and the coverage line enabled. Both check failures, pending cells, build
identities and role counts, cell identities and reference limits and truncation.
They also compare the verdict, which uses summary flags, and replay results,
which include outcomes for the replay cells. The day windows come from the
fixture's zone and UTC. The evidence comes from the raw rows, the by-day
tool's `served`, `reasons` and `coverage` fields, which show how a rollup or
fallback served the answer. At defaults every arm's outcome is evidence too.
Reference node IDs, per-arm summary lists and the listed summary diagnostics
vary even between identical runs, including before the summary zone existed.
With stamps and the coverage line enabled, a zone with an offset makes stored
summaries a few characters longer. This changes how near-identical summaries
rank in the capped reference lists and adds a merge in one synthetic store, so
the tests omit individual arm outcomes, and the rule that follows from them, in
that comparison.

The recent tool is also run with rollups off. The report records whether a
ready rollup or fallback served each answer, along with any reported fallback
reason. If the result includes textless raw handles, the cell reads the
referenced rows for scoring. A message whose words stand in `messages` counts
as returned by its store ID, also when it is shortened. A line of tool calls
doesn't count, because it shows no output. A raw day with rows and no usable evidence is
`unusable`.

`boundary.json` contains all arm outcomes, event IDs, summary lineage and
spans, and replay role counts. `boundary.md` lists the misses beside the gold
for raw rows and compacted summaries. Raw coverage uses event IDs. Summary
coverage uses the event span of the descendant messages and records
straddling content separately. Each cell records the reference summary IDs from
the same query without time bounds, using the tool's maximum limit. Because
`lcm_recent` requires a period, its reference is the union of calls for all
asked UTC days in each rollup mode. The report records the limit and flags
truncation when the tool signals it, reports more results, or returns a full
page. `boundary.md` lists each tool's reference limit and number of truncated
groups, counted once per store, replay shape, build, and rollup mode.

Only reference summaries that overlap the asked local day contribute to gold.
The report lists each arm with empty gold as `reference_vacuous` and each arm
that returns an in-day summary absent from the reference as
`reference_incomplete`. An arm that uses a truncated reference is marked
`reference_truncated`. Any of these flags makes the summary check untested.
The summary diagnostics still record out-of-day hits. For compacted cells
with a tested summary, the summary outcome decides unless a raw `split` or
`wrong` is worse. An empty raw result leaves the tested summary outcome in
place. With a reference gap, raw rows decide unless out-of-day summaries show
a worse result. A majority of returned summaries outside the day scores
`wrong`, and any other out-of-day hit scores `split`. A raw `unusable`
result stays `unusable` in a gap cell.

Each tool's local arm must repair UTC splits, wrong days and unusable results
and must stay exact wherever UTC was exact. An empty UTC answer on these
populated fixture days counts as missing coverage, so the local arm must be
exact. The UTC control must be exact under both arms. A tool with a reference
gap in every compacted cell for an arm has that summary level marked UNTESTED.
The CLI exit status records report generation and the report itself records
the measured verdict.

Replay writes all 48 Bangkok event rows on 29 November. The timed shape
supplies host timestamps on all rows, and the untimed shape supplies them
only on user rows (issue #1978). Raw `lcm_recent` uses stored event time to
decide whether the replay day has rows. Replay has a separate verdict. This cell
exercises synthetic in-process data and scripted summaries. Live host
timestamps, first-bind backfill, model summaries and reader guidance are
outside its evidence.
