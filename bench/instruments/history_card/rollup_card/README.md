# Day-rollup card

This card tests whether the first-level rollup input setting earns a proposal
for the default on new stores. Its bars were fixed before the first model call. It uses
constructed UTC project conversations, paired stores and the real rollup
builders. Messages contain relative time words or no time words; their stored
timestamps carry the dates. The first-level sources target 2,500–6,000 tokens.
A pass does not close the old-store rebuild gate. It says nothing
about real chats, local days, dated lines, the reference agent's summary model
or normal compaction scheduling.

A week or month whose input has at most 512 tokens is stored without a model call.
The prepared controls switch that off, because their faults sit in the model's
answers; one control sets 512 again, as in the product, and scores such a week and
month.

## Run

Use Python 3.11 or newer. Run from the root of a single committed checkout. Use a fresh output directory
outside that checkout. Keep it for the pilot and all ten measured histories.
The model stages use Track S's Codex Sol low lane and reader. They spend model
calls. Set `CODEX_HOME` to an existing dedicated, signed-in Codex home. Each stage
gets a fresh `HERMES_HOME`. The card leaves sign-in material alone. The summary
and reader commands ignore user configuration and disable environment context,
permissions instructions, apps instructions, skill instructions and online apps
(`features.apps=false`). A `config.toml`
in the Codex home must be readable TOML with only `cli_auth_credentials_store`
and `shell_environment_policy` as permitted top-level keys. Before each
live stage an offline `codex debug prompt-input` probe checks for leaked dates,
time zone and global instructions and pins the length and SHA-256 of the
model-visible input (transport IDs and creation timestamps excluded).
Configuration uses product defaults with embeddings disabled and sets
`summary_timeout_ms` to 600,000 in both arms, allowing for CLI startup time.
The fixed groups do not replay compaction scheduling or its time budgets.

```sh
CARD=bench.instruments.history_card.rollup_card.run
OUT=/path/to/new/card-output
python -m "$CARD" generate --out "$OUT" --pilot
python -m "$CARD" summarise --out "$OUT" --pilot
python -m "$CARD" check --out "$OUT" --pilot
python -m "$CARD" build --out "$OUT" --pilot
python -m "$CARD" read --out "$OUT" --pilot
python -m "$CARD" score --out "$OUT" --pilot
```

Only proceed after the pilot gate passes. If it misses, revise the constructed
history before the ten and use a fresh output directory. Keep the final design's bars fixed.
Both pilot and measured stages require a clean checkout. If the commit
changes, use a fresh run and pilot at that commit.

```sh
python -m "$CARD" generate --out "$OUT"
python -m "$CARD" summarise --out "$OUT"
python -m "$CARD" check --out "$OUT"
python -m "$CARD" build --out "$OUT"
python -m "$CARD" read --out "$OUT"
python -m "$CARD" score --out "$OUT"
```

The first receipt pins the commit, card file hash, Python version and active
token counter. The ten require a passing pilot at that same identity. Each seed
has a receipt for each stage.
Stages print progress counts. Keep intermediate arm outcomes sealed until all
ten histories finish. The final score contains individual scores, paired
intervals, missing periods and the verdict. The pilot has its own gate receipt with both arms. Terminal pilot output shows
the gate, the off arm and common diagnostics, including nearest-rank p95 and
maximum call time by live stage.
The pilot reports escalation levels, exact source copies and token counts for
first-level and merged summaries, and fails if more than a tenth of the first-level
summaries are source copies. Its `pilot-dating.jsonl` lists each value occurrence,
assigned date or range, dating rule, acceptance and surrounding text. It also
lists explicit dates outside November 15–December 7, 2026 in first-level
summaries and rollups, with separate counts in the pilot receipt.
Week and month value retention each require mean on-minus-off presence of planted
values ≥ −5 percentage points, alongside the dated-retention bars. B2 uses mute
if off gets fewer than 20 of 400 answerable questions right. On then needs ≥ 80
right and ≤ 20 of 200 none questions wrong, counting invalid replies as wrong.
Otherwise the 90% on-minus-off answer interval's lower end must exceed −5 points
and mean on-minus-off none accuracy must be ≥ −5 points. The score names the form,
reports answerable right and none wrong for both arms, and both intervals.
Fewer than 20 off-arm false dates takes precedence and yields INCONCLUSIVE.
The score reports wrong dates on empty days as separate totals over all ten histories (`empty_false_off`, `empty_false_on`), which no bar uses.
Scores include a diagnostic count for questions whose fact was said outside the window.
The attempt journal includes tokens reported by the lanes and failed attempts.

Stop with Ctrl-C. Repeat the same stage and output directory to resume.
Finished seeds are reused. An interrupted or faulty stage starts in a new
attempt directory from its completed predecessor's store. Its spent call slots
stay in the common journal and count toward the cap. A timeout or nonzero CLI exit retries the same prompt up to twice. Every try
counts toward the cap. A pin mismatch, usage limit or sign-in error stops
immediately. The cost bar uses successful calls from the finished build stage
for each history, with failed tries and abandoned stage attempts reported separately.
At 2,000 attempts the runner refuses further model work. No repeat after the
measured comparison. Before comparison, an instrument correction needs a new
run of all ten histories at the corrected commit.

## Prepared controls

The tests use generated stores, product prompts and prepared replies. They
exercise the real builders, the real recent reader input and scoring. The
fixed reader returns prepared answers. The test controls do not establish
actual model quality or a default-setting decision.
