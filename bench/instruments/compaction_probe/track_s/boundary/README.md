# Track S day-boundary cell

Run from the checkout root with the bench test dependencies:

```bash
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
| S | User time-zone setting, tracked in issue #3280 | Pending |

The recent tool is also run with rollups off. The report records whether a
ready rollup or fallback served each answer, along with any reported fallback
reason. If the result includes textless raw handles, the cell reads the
referenced rows for scoring. A raw day with rows and no usable evidence is
`unusable`.

`boundary.json` contains all arm outcomes, event IDs, summary lineage and
spans, and replay role counts. `boundary.md` lists the misses beside the gold
for raw rows and compacted summaries. Raw coverage uses event IDs. Summary
coverage uses the event span of the descendant messages and records
straddling content separately. Each cell records the reference summary IDs from
the same query without time bounds (or the union of all asked UTC days for each
`lcm_recent` rollup mode), and only reference summaries that overlap the asked
local day contribute to gold. Each tool's local arm must repair UTC splits,
wrong days and unusable results without making an exact UTC result bad. The
UTC control must be exact under both arms. The CLI exit status records report
generation and the report itself records the measured verdict.

Replay writes all 48 Bangkok event rows on 29 November. The timed shape
supplies host timestamps on all rows, and the untimed shape supplies them
only on user rows (issue #1978). Replay has a separate verdict. This cell
exercises synthetic in-process data and scripted summaries. Live host
timestamps, first-bind backfill, model summaries and reader guidance are
outside its evidence.
