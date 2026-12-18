# Long tool results

Find where a human-marked fact from a long saved tool result still appears.
The [fixed rule](RULE.md) compares stored summary text, the agent's next words,
and possible summary-input excerpts. The report measures one store and one
grader. Historical prompt visibility and actual use of a preview are unknown.
Stub wording is outside this pilot.

Use a closed, standalone SQLite copy with its matching `lcm-large-outputs`
directory (or the configured saved-result directory). Keep both frozen
throughout the run. The instrument makes a private database backup at draw
time and reads the saved-result directory in place. Start from the repository
root with the bench Python dependencies installed.

```bash
export HOME="$scratch/home" HERMES_HOME="$scratch/home"
mkdir -p "$HOME"
run=(python -m bench.instruments.long_results.run)
"${run[@]}" inventory --store "$copy" --payloads "$saved" --out "$out"
"${run[@]}" draw --store "$copy" --payloads "$saved" --out "$out"
"${run[@]}" view --payloads "$saved" --out "$out"
"${run[@]}" check --payloads "$saved" --out "$out" --judge
"${run[@]}" read --out "$out"
```

The inventory counts long results without a first-level summary. The draw
selects only results that such a summary covers. Claude Code forks count as
helpers and are left out of the draw, including forks marked during capture
whose parent has yet to be linked.

A person familiar with the work marks the decisive passage. In `view`, use
`:find WORDS` to see the total and the first 20 matches, including partial words
and matches across line breaks. Use `:all` for the whole result. Paste 8–200
characters that occur at most three times as whole words and first appear in
this result. Earlier messages and tool-call arguments in the session are
checked. End the passage with an empty line
and confirm the text shown. Enter `n` to keep the draft available for editing.
Type a replacement or use `:append` to add lines. If the passage repeats,
use the match count to choose a longer passage, or enter `:unknown` to count
the case in the report's repeated-passage row. Use `:correct` to amend the last mark,
`:no-fact` or `:unknown` to skip, and `:stop` to pause. Rerun `view` to resume.
The hour limits starts of new cases.

Run `check --judge` in a terminal to judge each summary and agent response.
Code matches show the highlighted passage with about 300 characters of context.
Use `:all` to see the full text. When code finds no match, the full text
appears immediately. Choose “says it”, “says it wrongly”, or “does not say it”.
This adds a short judgment for each code match. The reading distinguishes code
matches you confirm from facts you find on your own. Mark each covering
first-level summary separately. A single “says it” mark counts for S. Resuming
an older run asks for separate marks where one mark covered several summaries.
Agent text starts after the last result
of the same answer and stops at the next answer's result or a person's message.
Plain `check` counts pending judgments and scores the excerpts by code. Rerun
it after a correction. The reading needs at least 40 marked facts. Token costs
are estimates based on excerpt length at four characters per token.

Use a private local terminal without logging or screen sharing. Terminals show
the original text. The database backup and answer log are private mode 600.
Only the validated inventory, draw, findings and reading may be shared.
Keep screenshots, terminal output containing case text, and original files local.

Generate a synthetic copy with
`python -m bench.instruments.long_results.fixture "$scratch/generated"`.
Add `--rows 200000` for an inventory with that many stored messages.
