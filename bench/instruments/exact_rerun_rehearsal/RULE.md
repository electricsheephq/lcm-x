# Reading rule for the exact-search rehearsal (step 0), fixed 2026-12-17, before any data

**The question:** should `recall_exact_rerun_enabled` be on by default? The rehearsal answers for one store at a time. A generated store only proves that the script works; the decision needs the copy of a large real store. The release manager decides; this rule says what the numbers mean.

**What the setting can change at all.** The first word search is cut at a quarter of the time left when search by meaning is on. Only if it was cut AND the search by meaning found something, an exact query gets a second try of at most half the time then left. In every other case on and off are the same.

## Queries
- **Real ones (R):** every past `lcm_recall` query in the store's own tool calls that the product itself calls exact (an identifier, or a quoted phrase). They are never printed: an index, a hash and the kind.
- **Drawn ones (D):** 200 identifiers and 100 quoted phrases of three to five words, drawn from stored messages with a fixed seed, spread evenly over how many messages hold them (1, 2 to 5, 6 to 50, more).
- **The target** of a query is the set of message ids whose stored text holds it literally, found by a plain scan before the run.

## Runs
Both arms (off, on) for every query, three rounds, the order of the arms swapped each round, shipped time limits, a stub for the query's vector that makes no network call and always finds something. Then the same with four calls at once.

## Readings
| | Reading | Bar for "ready to be switched on" |
|---|---|---|
| **Reach** | Share of R, and of D, whose first search was cut with the setting off | none; reported first. Under 1% of R: "works, hardly matters" |
| **Enough data** | Queries of R and D together that were cut in at least two of three rounds | at least 30, else NOT READABLE and the setting stays opt-in |
| **Help** | Of those, the share with a target message among the delivered hits: on against off | on is at least 30 points higher, and the 95% interval of the paired difference stays above 0 |
| **Harm** | Queries with a target delivered off and not on, in at least two of three rounds | none |
| **Time, cut queries** | Wall time of the whole call, on against off | the 95th percentile with on stays under the recall limit (8 s by default) |
| **Time, other queries** | The same | the median differs by under 5% or under 50 ms, whichever is larger |
| **Four at once** | Calls that end with `timeout: true`, or with the reason "workers busy" | not more with on than with off |

**All bars met:** I propose the default to the release manager. **One missed:** it stays opt-in, and the report names the bar. **No bar, query set or limit changes after the first run on a real store.** A fault of the script is fixed and the whole run repeated, with a note.

## What it will not show
Whether an agent asks exact questions at the right moment, whether the answer built from the hits is better, and how another store behaves.

## Amendment 1 (2026-12-17, after the first run on a GENERATED store, before any run on a real one)
The bar "Time, other queries" was 5% only. On the generated store those calls take 4 ms, and off and on differed by 0.23 ms (5.8%), which is noise: the setting does nothing in those calls. The bar is now 5% or 50 ms, whichever is larger. It is looser; nothing else changed. The generated run's other misses stand as they were read.

## Amendment 2 (2026-12-17, after the script's review, before any run on a real store)
The review showed that the rule as written could say READY for a wrong reason. All points but the last make it stricter or leave it as strict.
1. **Targets leave out the results of LCM-X's own tools.** A past `lcm_recall` result repeats its question word for word. Every real query would have had its own old answer as a target.
2. **A target is judged as the search sees text:** upper and lower case are the same. For a query with quoted phrases a target holds every phrase; words outside the quotes do not count. For an identifier it holds the identifier.
3. **Each query counts once.** Queries that the product's word search treats as the same are one query, in R and in D. How often each was asked is reported beside the reach.
4. **"Enough data" counts only queries that have a target:** at least 30 that were cut in at least two of three rounds and have one. "Help" uses the same set. Cut queries without a target are counted and named in the report.
5. **Order effects:** one warm-up pass is thrown away, and before each block the script waits until the search workers are free.
6. **Also NOT READABLE:** the store's word index is still being rebuilt, or there are no queries that were not cut.
7. **A band of D with too few candidates** is reported and does not by itself make the run unreadable.
