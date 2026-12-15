# S2 real-clock recall cell

This cell measures whether workers abandoned by the optional exact full-text rerun keep slots in the four-worker pool long enough to cost later light recalls full-text hits or coverage. Both arms run in fresh offline processes against the current tree. The history card’s embedding stand-in supplies a usable summary vector so the first full-text attempt can be capped. A dense set of identifier matches makes the heavy query expensive on SQLite’s normal search path. The light query searches for a single planted message.

## Run

From the repository root, pick new output directories on the bench. Calibrate on that host to get the first scale where the heavy query takes more than 4.0 seconds and the light query takes less than 0.5 seconds with the cap lifted.

```bash
python -m bench.instruments.s2_realclock.run --calibrate --scale 4096 --out "$scratch/calibration"
```

Scale counts dense synthetic messages. Calibration grows one store and records each tested scale and timing in `calibration.json`. Use its `selected_scale` as `SCALE` below. The SQLite store limit defaults to 1900 MiB and can be changed with `--max-store-mib`.

```bash
python -m bench.instruments.s2_realclock.run --arm all-off --scale "$SCALE" --out "$scratch/all-off"
python -m bench.instruments.s2_realclock.run --arm s2-on --scale "$SCALE" --out "$scratch/s2-on"
python -m bench.instruments.s2_realclock.read "$scratch/all-off" "$scratch/s2-on"
```

Each arm runs four rounds by default, with four heavy calls followed by four light calls per round. Use `--rounds`, `--heavy`, and `--light` for rehearsals. Both arms keep paged read off and the shipped eight-second recall deadline. `results.jsonl` captures each call and its pool state at entry. `runs.jsonl` captures each admitted full-text worker from entry through connection and watchdog cleanup. The caller’s capacity rejection is recorded even when recall reports the generic unavailable reason. `meta.json` identifies the run and its starting load. `DONE` marks complete arm output.

The reader compares full-text hits on matched light calls and checks for newly busy full-text workers on every matched call. A release reading needs at least four rounds with four heavy and four light calls per round. Starting load above 2.0 in either arm voids the pair. Otherwise, fewer light-call hits or a newly busy pool with S2 on means S2 stays opt-in. If neither happens, the first-attempt caps, S2 rerun expiries and all-off light calls must pass their controls for S2 to go on by default.

```bash
python -m pytest bench/instruments/s2_realclock/tests/test_s2_realclock.py -q
```

The tiny smoke exercises both arms and expects G3 to report VOID. The cell runs sequentially and uses synthetic data. Its results cover neither concurrent calls nor production stores, and omit the product timing-line count.
