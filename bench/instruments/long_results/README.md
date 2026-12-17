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

A person familiar with the work marks the decisive passage. In `view`, use
`:find WORD` for context around matching lines, `:all` for the whole result,
and `:no-fact`, `:unknown` or `:stop` as prompted. Rerun `view` to resume.
The hour limits starts of new cases. Rerun `check --judge` to resume judging
the unresolved summary and agent text. Plain `check` computes the literal
matches and shows the number of manual judgments pending.

Use a private local terminal without logging or screen sharing. Terminals show
the original text. The database backup and answer log are private mode 600.
Only the validated inventory, draw, findings and reading may be shared.
Keep screenshots, terminal output containing case text, and original files local.

Generate a synthetic copy with
`python -m bench.instruments.long_results.fixture "$scratch/generated"`.
Add `--rows 200000` for an inventory with that many stored messages.
