# Exactly-once ingest: one model for retries, replays and restarts (design r3.8)

Tracker: #1993 (v0.30.0, "nothing lost"). Status: reviewed; ready for phase P1 (2026-10-28). Phase P1 is tracked in its own issue, linked from #1993.

**Review history.** Four rounds of independent review shaped this design: a Codex gpt-6-astra reviewer and Claude review workflows (several lenses, skeptics and a critic). Each round's findings were folded before the next. The last two rounds checked only the P1 parts, and both reviewers returned READY FOR P1 on r3.4. r3.5 (2026-11-06) adds the gate definitions for P1h in §5 and moves the rank-5 and cost-fallback counters to P2; it changes no rule. r3.6 (2026-11-06) corrects the lock and busy bars in §5 after the first P1h measurements. It changes no rule, but it changes when M5's fallback is due: on a view of new rows, above 1.25 times v0.29.2's hold rather than above r3.5's absolute bar. r3.7 (2026-11-06) makes the busy bar the P1 lock gate: the hold ratio on a view of 2,000 new rows becomes a reported value with a regression tripwire at 2.25 times v0.29.2, and M5's fallback is shelved unless the busy bar fails (§5, M5). It changes no rule. r3.8 (2026-11-06) splits the release: v0.30.0 ships P1 and G, and P2 (the classifier flip after its shadow) ships in a v0.30.x train, with the P2 shapes that the v0.30.0 gate would otherwise need named as known limits (§5). It also completes the §4 child map. It changes no rule. r3.9 (2026-11-07) names undo-retained rows in §5: copies of turns the host undid are reported in their own count, not scored as surplus, when their host stamp proves they are the undone occurrence. It also names latency from busy waits that succeed as a coverage gap that the busy-bar run reports (§5). It refines how the gate scores surplus; it changes no ingest rule.
- Finding ids from those reviews (A1-A12, L1-1 to L5-10, "Astra n") stay in parentheses for traceability. The review record itself is not published. In §5a, A and C mark the Codex and Claude reviewers' findings.
- In §1 and §5, C1-C3 name the three commit points, and C4 names an emission-write failure followed by a restart; the injected-crash cells are built on all four (r3.5).
- E1-E7 are this design's rules (§2) and M1-M16 its decisions (§6). I-numbers (for example I1 and I5) are the invariants in [docs/invariants.md](invariants.md).
- File and line references are at commit da6f6d4aa37ee5a0a70321391ebb2baaaedde9b4 (main on 2026-11-05), where every one was re-checked. The design was first written against v0.29.1-rc2 (0eb6e8736ac0361341b3f29ebfb8e30e5b4dabc5).

## 1. Problem
- `messages` has no identity key (store.py:522-540). Exactly-once is an in-memory decision made before the INSERT.
- The cursor and the in-process proof live in memory only (frontier_state.py:7-16). A cold start rebuilds them by tail matching, and when that fails it re-stores whole batches ("persisted ambiguous delta", reconcile.py:3054-3063).
- Decision evidence commits apart from the rows: before the INSERT (C1), after it (C2), and with the cursor advance (C3).
- Unkeyed rows are decided by position. A replace or a merge counts as not-new, so the change is lost (#7).
- The host uid is shadow only (#643).
- These cause the open children. Each gets a point fix, and new shapes keep arriving.

## 2. Invariants
- **E1 No skip without proof.** A host row is skipped only when a proof binds it to one specific stored occurrence or LCM emission. Ranks 1-4 and the anchored run are strong proofs. Rank 5 is weak and is accepted only where §3.4.5's counts make the match certain. With no proof, store.
- **E2 One binding per occurrence.** An occurrence has an immutable id and a sortable ordinal in its lineage (§3.1 item 1). UNIQUE (lineage, ordinal) over stored, migrated and ambiguous bindings enforces E2 and is the M5 backstop.
- **E2b Consume once, and one key order.**
  - Within one incoming view, each stored occurrence is bound at most once across all ranks.
    - A tool segment debits its assistant row and all its results together, or nothing.
    - A surplus copy falls to the next rank, then to NEW.
    - One stored row is bound twice only through a composite_part or split_part witness.
  - **Key order:** uid > stamp > tool_call_id > position. A disagreement on a stronger key vetoes every weaker rank before it runs: the candidate is not bound, and the row is stored with `possible_replay_of`.
  - A disagreement needs both values known; missing never disagrees.
  - **Stamp disagreement:** the incoming row has a stamp, the candidate has recorded stamps (its binding, usable observations and `messages.observed_at`), and the incoming stamp is none of them. It vetoes rank 3 (#1967), rank 4 once the emission's observed stamp is recorded (#1003), and rank 5. `observed_at` is veto-only: it never witnesses or makes an occurrence keyed.
  - **Unkeyed** means no known stamp (absent, or the lineage marked or planned `stamp_unreliable`) and no uid keyed in this uid mode. In `on`, an eligible latest uid binding keys the incoming row even when it binds a different occurrence (`test_c_run_keyed_incoming_uid_other_occurrence_h4`, `test_c_run_keyed_incoming_uid_other_occurrence_window`). In `shadow`, a uid never keys or witnesses a row; known unequal uid sets still veto. In `off`, matching treats uids as absent.
- **E3 Atomic ingest.** Rows, bindings, vectors, relations and evidence commit in ONE `BEGIN IMMEDIATE` transaction on the store connection.
  - The classification may run first on a ledger snapshot outside the lock. Inside the lock the transaction re-reads the lineage's view_seq and marks, and classifies again under the same rules if either changed (§3.2).
  - The one exception is pending session-end tails (§3.5).
- **E4 Visible doubt.** Nothing is deleted.
  - A **plausible candidate** for a row is an occurrence in the same lineage that a rank proposed for it and that a rule then rejected: the window, the order, a veto, a tie, the cost fallback, or a refused emission.
  - Every row stored while it had a plausible candidate carries `possible_replay_of` to that candidate.
  - Every changed-slot NEW carries `supersedes`; its target may be a generated entry.
  - A stored NEW row with an LCM generated marker, whether or not a descriptor exists, carries `generated_unproven` (§3.3).
  - The doctor reports all three (§3.9).
  - In anchored views, a row with no candidate is plain NEW, so repeated ordinary content ("ok", "continue") gets no relation. Under h4, an otherwise candidate-free row equal by identity to a kept binding gets `possible_replay_of` to the newest such binding lineage-wide, reason `head_h4`.
- **E5 Ranked proof.**
  1. **Host uid, eligible.** The binding is canonical or a recorded revision, `disagree_seen` = 0, and a pre-ledger binding has `proof_kind` = stored_new. Rank 1 decides only in uid mode `on` (M16).
     - An ineligible binding authorizes no skip. Its uid still vetoes weaker ranks when it disagrees.
     - Rank 1 and every E5a outcome require a hit inside the Window. An outside hit (every h4 hit included) is NEW with `possible_replay_of` and no `supersedes`, in `shadow` and `on` (#1449). Every stored NEW row whose valid uid is already bound plans a `version`/`version_new` binding, at every head, including identical stored copies. A uid first bound earlier in this view counts as bound. Rank 1 is consume-once and exempt from Order: keyed reorders stand, and are counted.
  2. **The anchor:** role, host stamp and identity digest (§3.1).
  3. **tool_call_id plus identity,** scoped to the nearest preceding user row in the view; without one, the leading gap (at or after the head and before the segment's next placed row). Unresolved tool rows never reach rank 3. A stamp disagreement vetoes it; a stamped incoming row also needs a candidate with a positive stamp. `observed_at` never supplies that witness. Evaluate the anchor after non-segment rank-2 placements survive Order; when it is NEW, its tool segment is NEW unless each row has its own eligible uid in `on` (the #1869/#1838 retry loss). Unstamped rank 3 assumes call ids are not reused for fresh executions under one user anchor. A trailing unstamped assistant outside the segment still waits for rank 5 (`test_c_gateway_anchor_rank2_then_rank3_no_run`, `test_gateway_no_run_twin`).
  4. **The emission descriptor,** for generated rows. It binds at its output index within its emission vector, at most once per view. Once the emission's observed stamp is recorded, a disagreeing stamp vetoes it (#1003).
  5. **Ordered alignment** (weak, §3.4.5).
- **E5a A rank-1 hit only resolves the uid to its revisions (A1, #1428; Astra 5).**
  - Incoming content equal to the latest revision (identity digest or alias), with the absorbed-uid set a subset of that revision's constituents: REPLAY.
  - Equal to an earlier revision: a revert. Inside the Window it is stored NEW, with `supersedes` to the latest revision, `possible_replay_of` to the matched one and the uid's next `version` binding. An older revision never replays, including through the run or in `shadow`.
  - An extension of the latest revision: PARTIAL (§3.4.6), with that revision as base. The uid witnesses the extension even when the stamp changed.
  - Any other content: NEW plus `supersedes` to the latest revision, recorded in the same transaction as the uid's next revision.
  - The canonical binding never moves. UNIQUE (lineage, uid) holds on it.
  - An unknown absorbed uid classifies its own constituent. A merged scaffold's outer uid is engine-minted, so its match may come from rank 2.
  - In `shadow`, the same uid lookup and Window test apply, but only the NEW outcomes decide. Equality to the latest revision (including an unwitnessed name-elision alias) or an extension continues to weaker evidence without consuming the binding; REPLAY and PARTIAL remain `on`-only.
- **E5b Same-stamp rules.**
  - Same stamp, and the identity is in the stored occurrence's alias set: REPLAY, subject to E5c and E2b.
    - The alias set covers the pruned-tool alias (`reconcile.py::_pruned_tool_output_identity`, #773), host-rewrite overrides, carrier strip (`reconcile.py::_message_replay_identity` via `_generated_context_carrier_remainder`), and an externalized stub equal to its raw output (`reconcile.py::_message_replay_identity` via `load_externalized_payload`, #588).
    - It applies at rank 2, and at rank 3 when the incoming row has no stamp (scoped to the user anchor).
    - A named stored tool row also has a name-elided alias for a nameless incoming row, but only with its own equal-stamp witness or eligible equal uid in `on`. Without one it is NEW with `possible_replay_of`, reason `no_witness` (C4); name omission never extends the run or sets the head. Named means the binding identity carries a name, even if `messages.tool_name` is NULL. A digest-equal nameless stored form proves no name was elided; otherwise an empty-name tool alias requires the witness (the conservative fallback when the ledger cannot establish the name). A genuinely nameless externalized-stub alias keeps rank 3; `test_c_c4_externalized_stub_alias`.
  - Same stamp, and the identity extends the stored one: PARTIAL (the §3.4.6 guards).
  - Same stamp, any other identity: NEW plus `possible_replay_of`.
  - A row that goes from no uid to a known uid gets a uid binding for its existing occurrence (#1836 item 4).
- **E5c Position agreement.** A rank-2 or rank-3 match, or an alias match, is accepted only when it is position-agreeing:
  - **Window:** the occurrence's ordinal is at or after the view's head (§3.4.3).
  - **Order:** inside its gap, the match is in EVERY largest order-consistent set of matches (§3.4.4).
  - A match that fails either is NEW plus `possible_replay_of`: at worst a visible duplicate, never a loss.
  - Rank 1 needs the Window only.
- **E6 Generated rows** bind by emission descriptor only. Descriptors are durable before the host sees the list (§3.3). If the emission write failed, a returned generated row is stored with `generated_unproven`: visible, never silent.
- **E7 Frontier, diagnostic only (A5).**
  - The frontier gate stays today's exact contiguous-coverage and duplicate-source checks (lifecycle_state.py:1110-1132).
  - E7 itself (the frontier is at most the highest store_id bound in the adopted generation) is checked and logged at each adoption (§3.3). A lagging frontier loses nothing (engine.py:11203-11222 already reports a stale advance).

## 3. The model
### 3.1 The ledger: one write rule and its tables
**M11, the write rule.** The ledger records only facts the view vectors cannot reproduce:
- a stored row;
- a uid or a uid revision;
- an LCM emission;
- a relation between stored rows;
- a new stamp observation for a bound occurrence.

A replay with an unchanged stamp writes nothing except the view vector.

1. **Occurrence bindings:** `occurrence_bindings(occ_id, lineage, ordinal, store_id, identity_digest, stamp, disposition, key_rank, view_seq)`.
   - `occ_id` is immutable and never reused. Every other table, every vector and every parent link refers to an occurrence by occ_id. Only this table holds the ordinal, so re-spacing ordinals rewrites one column (Astra 9).
   - The disposition is one of: stored, migrated, ambiguous, composite_part, split_part. The tag `migration_residual` marks a row that migration stored (§3.6).
   - composite_part and split_part rows are relations: they bind existing stored rows as parts of another occurrence.
   - UNIQUE (lineage, ordinal) WHERE the disposition is stored, migrated or ambiguous (E2).
   - **Ordinals** are sparse 64-bit sortable labels.
     - An appended row takes the lineage's last ordinal plus 2^20.
     - A row placed inside a gap takes a midpoint between the two ADJACENT EXISTING ordinals of the lineage, of any disposition (L3-1).
     - Rows in one gap are assigned in view order.
     - A NEW row is placed after every existing ordinal in its gap that this view did not place, because new events follow dropped ones. A supersedes row is the exception: it takes the midpoint right after the row it replaces.
     - Generated entries have no ordinal (L3-7).
   - **Re-spacing:** when a gap has no integer midpoint, the ingest re-spaces the smallest window of neighbouring ordinals that leaves every gap in it at least 2^10 apart. It runs in the same transaction, and is logged and counted.
   - Indexes: (lineage, ordinal), (lineage, stamp, identity_digest), and (lineage, identity_digest). Ranks 1-3 find candidates lineage-wide through them, from any epoch; E5c then decides.
   - Kept forever.
2. **Uid bindings (A7)** reuse the canonical `host_uid_bindings` shape (store.py:1470-1476) and are written inside the ingest transaction.
   - The canonical binding carries UNIQUE (lineage, uid). This is the only place uniqueness on a uid is enforced; view entries carry no uid.
   - Revision rows (lineage, uid, revision, occ_id) record the content revisions (E5a), using host_uid.py's existing version kind (host_uid.py:320-330).
   - The absorbed-uid constituent bindings (A1) live here too.
   - `disagree_seen` and `proof_kind` decide eligibility (E5 rank 1).
   - The uid modes are defined in M16.
3. **Emissions:** `emissions(lineage, view_seq, output_index, descriptor_digest, kind, source_store_ids, state, next_occ_id, observed_stamp NULL, recovered_store_id NULL)`.
   - Kind is one of: summary, carrier, scaffold, recovery, projection. These are the rank-4 descriptors.
   - The state is proposed, adopted or refused (§3.3).
   - `next_occ_id` is the first occurrence that followed the generated rows in the returned list. It gives a head when the emission's vector has been evicted (§3.4.3).
   - A recovery emission records (emission, observed stamp, recovered store_id) on the first ingest that observes it (A11, #1523).
4. **Stamp observations:** `stamp_observations(lineage, occ_id, stamp, kind, view_seq, source)`.
   - **alt_stamp:** the occurrence arrived bound strongly (rank 1 or the anchored run) with a stamp not yet recorded for it.
   - **carried_stamp:** the row was stored at its absent predecessor's stamp, carried, not observed from the host. The LCM carrier's stamp lives in `ledger_emissions.observed_stamp` (P1c).
   - **source** is `ledger`, or `legacy` when it is read from a legacy relation (§3.6).
   - An observation is usable from the next view on. A row never certifies itself with the stamp it brought (Astra 7).
   - At most 4 per occurrence and kind (L3-8, L5-9). Reaching the cap on 3 distinct occurrences of a lineage, each capped in either kind (an occurrence capped in both kinds counts once), marks the lineage stamp_unreliable (M14).
   - Readers that need host time for a NULL `observed_at` take the binding's stamp, or else the earliest observation (#1978, L5-10).
   - Older-reader `messages.observed_at` backfills contribute to vetoes only. They are never positive stamp observations or replay witnesses (PR review 1).
5. **View vectors (M10):** `ingest_views(lineage, view_seq, kind, state, entries BLOB, prefix_chain BLOB)`.
   - Kind is ingest or emission.
   - Each entry is (identity_digest, stamp_digest or NULL, uidset_digest or NULL, occ_id or descriptor id). uidset_digest covers the uid and the absorbed-uid set, so a view whose only change is a uid or an absorbed uid does not match its previous entry (#1428).
   - The prefix chain is a running digest over the three digests of every entry.
   - The last 2 of each kind are kept per lineage.
   - Only ingests write vectors. A decided tail retry (§3.5), and at P2 an S3 end (§3.7), write bindings and no vector (L3-5).
6. **Lineage marks (§3.6):** `lineage_marks(lineage, max_store_id, legacy_proof_digest, max_leaf_id, stamp_policy)`, one row per lineage.
   - At P1 the ingest transaction writes only the store mark, when it changes: "examined through", including counted unbound residuals (L4-10). A `no_view` cold-tail ingest binds exact matches but leaves the mark unchanged because its view can be older than history.
   - The leaf-mark writer is P2 (§5a): `dag.add_node` (dag.py:277) uses a separate connection, so its transaction has no ledger owner (L4-7).
   - Proof-mark writers are P2 (§5a): the compress() exit write, rotation re-key, reset clear and `_rewrite_own_carry_ranges` (reconcile.py:2743). The digest will cover the per-session proof keys and exclude created_at (L4-2, L5-4).
7. **Meta:** the per-store digest salt lives in a ledger meta row in the same file, so backups and copies keep it (M4). A ledger whose salt is missing is unreadable. The store is then treated as pre-ledger and re-migrated with a new salt (§3.6), which is a lazy binding-only re-migration on a later incoming exact copy, never a mass re-store.

Two definitions:
- **The durable cursor** is the newest ingest vector. A cold start finds the anchored run against it (§3.4.2). At P1 that run is one more candidate in today's cursor choice, never a replacement for tail matching (§5); at P2 it is the classifier's base.
- **identity_digest** is a per-store salted digest of the PRE-redaction identity tuple (M4). A redaction-policy change therefore cannot change a ledger-era identity (#758). The salt stops precomputed lookups across stores. A reader of the same file holds the salt and can still test a guessed text, so the digests are not a confidentiality control. Pre-ledger rows keep today's matching until they are migrated (§3.6).

### 3.2 One transaction per ingest
In order:
1. **Outside the lock:** compute every row's digests and the prefix chain. This step reads no store state. The view factories must be pure and cheap, because a retry re-runs them.
2. **`BEGIN IMMEDIATE`,** opened explicitly before the ingest's first store read. Today it starts at the first INSERT, so the reads run outside the lock (L5-7). Classification (today's decisions at P1, §3.4 at P2), the evidence it records, the rows and the complete write list then run inside this one transaction. Every read sees this ingest's own writes, and no other writer can interleave, so there is no snapshot to re-check.
   - The per-ingest counters measure the lock-hold time against the §5 absolute lock bar; the relative measure and its tripwire (r3.7) are read from a lock monitor on both trees.
   - **Fallback, due only if the §5 busy bar fails (r3.7):** classification moves out of the lock. It runs against a snapshot (the lineage's vectors, marks and view_seq, plus the store's write generation as the baseline) with its evidence staged in memory. Inside the lock the ingest re-reads view_seq, the marks and the store's write generation (`PRAGMA data_version`, store.py:1296-1300), which also moves when an older reader on another connection commits an `alt_stamp` relation or an observed_at backfill. If any of them changed, it classifies again inside the lock under the same rules and budget.
3. **Insert the rows.**
   - `messages.observed_at` is written ONCE at INSERT from the row's own stamp, and never updated.
   - At P2 the observed_at backfill UPDATEs are retired, so an old row never takes a new stamp (#1512). At P1 today's NULL-only backfill stays, inside the ingest transaction, because today's anchor finds its candidates through observed_at (identity_anchor.py:289-291).
4. **Write the complete list (L5-6):**
   - occurrence bindings, including any re-spacing;
   - the ingest view vector;
   - the store mark, when it changed;
   - the relations: composite (forward composite_part is today's `composite` relation), split, `composite_of` (on a stored copy C: one row per segment, naming the stored row each segment repeats, or NULL for the host's leading todo scaffold), supersedes, possible_replay_of and generated_unproven; `adopted_from:<P>` is a `ledger_meta` key pointing to L;
   - uid canonical, revision and constituent bindings;
   - stamp observations;
   - the anchor carry metadata;
   - a recovery-emission binding on its first observation (A11);
   - emission state changes (adoption);
   - migration bindings (§3.6);
   - the stamp_policy mark.
5. **COMMIT.**

Rules:
- A rank-1 disagreement blocks any rebind.
- Concurrent writers serialize on the lock. The UNIQUE indexes are a backstop that sends the loser back to classify again (M5).
- Today's decision evidence (the C1 data) is written inside the same transaction and gets no commit of its own. The classifier reads it back on the same connection. Under the fallback in step 2 it is staged in memory instead.
- **At P1 the writers on the ingest path defer to the ingest transaction's owner** (`MessageStore.ingest_atomic`):
  - `backfill_observed_at_many` and the insert retry wrapper (sqlite_util.py:70-106) drop their own `with conn:`, which would commit or roll back the open transaction;
  - `_host_uid_write` (store.py:1546-1557) and `_host_uid_count` (host_uid.py:479) join the transaction instead of refusing it;
  - `update_metadata_json` (store.py:2131-2150), which opens its own `BEGIN IMMEDIATE`, is not called inside it;
  - a SQLITE_BUSY_SNAPSHOT inside the transaction rolls it back, and the ingest retries once from classification;
  - the tests that pin the own-transaction rule change with them (tests/test_host_uid_shadow.py:1023-1044 and the ingest-trace golden test).
- Faulted ingests close here (#1815: three shapes that duplicate or skip the retry). A failed transaction leaves no partial evidence, and the retry classifies again.
- `get_status()["ingest_lock"]` reports bounded per-attempt lock-hold quantiles (measured to the end of the store's transaction block) and cumulative buckets, emission holds, respaced totals and busy attempts. Records carry route, attempt, outcome, hold_ms, view_rows, rows_classified, rows_written, bytes_written, respaced and busy (attempt failure and ledger-counter delta).
- Each ingest counts its lock-hold time, rows classified, bytes written and re-spacings. These are the §5 instruments. Rank-5 DP cells and cost fallbacks are P2 counters; they are absent at P1, because rank 5 is P2 (r3.5).

P1 shadow notes (P1b-2b, `LCM_INGEST_LEDGER=shadow`, default; `off` preserves Part A's SQL stream):
- **X1:** ledger batches use strict SAVEPOINTs inside `MessageStore.ingest_atomic`; adoption has its own savepoint before emission retries and classification. Ordinary isolated failures fail open, while busy errors, cancellation and integrity loss keep owner semantics.
- **X2:** existing vector bits are stamp 1, uidset 2, descriptor 4, unbound 8.
- **X3:** decided tails with frozen evidence write bindings; fallback tails and S3 writes remain unbound until a later own-session exact re-bind (P1g). Never-resumed sessions remain P2 work.
- **X4:** `key_rank` is NULL; ranks are P2.
- **X5:** alt_stamp observations require a bound same-lineage occurrence and successful evidence-savepoint release at today's relation sites.
- **X6:** `add_stamp_observation` retains its existing trigger; nothing reads `stamp_policy` for decisions.
- **X7:** P1 does not re-read `PRAGMA data_version`.
- **X8:** `view_seq` is store-global, shared by an ingest's bindings and vector, and allocated only when needed.
- **X9:** `plan_ordinals` places new rows in view order between pre-existing same-lineage neighbours; crossed bounds skip the ledger batch, and respacing is atomic and logged at INFO.
- **X10:** `MessageStore.ingest_atomic` owns the transaction; ledger setup occurs separately at session start.
- **X11 (P1g):** the store mark means examined through, not max bound. The indexed own-session lag probe excludes this ingest's stored ids. Failed, crossed, read-only, too-large and `no_view` attempts leave the mark behind; residual rows require P2's anti-join base (§5a).
- **X12:** missing named non-fork ancestry is provisional only for the ledger, bypasses the legacy cache, and is never persisted; persisted complete lineage wins over later unresolved or drifting lookups. P1f adopts provisional history at transaction start, before the cold cursor's first resolved turn.
- **X13:** an ingest vector carries a ref for a row this ingest stores, an anchor match to exactly one binding, or a successful P1g exact migrated pair after its savepoint releases. A prefix row without an anchor binding or an exact re-bind remains unbound in the new vector. Carrying refs across a verified prefix is new matching, left to the cold-start cursor reader, which needs it before it reads a vector.
- **X14:** the persisted lineage remains keyed by session id, as the store keys session rows. A store shared by two Hermes homes that reuse one session id keeps the first home's lineage and counts `ledger.lineage_drift`; P1f retains this key and adds the `adopted_from:<P>` forwarding record.
- **R3/R17 deviation:** skip an equal-prefix-chain ingest vector when no new binding, observation or newly resolved ref changes it; an unavailable mapping alone does not invalidate the prior vector. This avoids per-turn write load on no-op turns.
- Preparation hashes the full raw view before BEGIN, including absorbed uids, and records `ledger_digest_ms`; the savepoint records `ledger_ms` within lock hold. Latency on real hosts remains unproven.

### 3.3 Emissions: proposed, adopted or refused (A4)
**M10, the generation model.**
- A generation is an emission epoch: it changes only when `compress()` returns a list.
- Every ingest writes an ingest view vector inside its own transaction.

The pieces:
- **Leaf mark.** It is written by `dag.add_node` (§3.1 item 6). A failed exit write after a leaf publish therefore cannot trip rollback detection.
- **Final-output write.** `compress()` gets ONE exit function, and every return path calls it (L5-8): stub-first, recovery, fit-only and exception.
  - The function writes the emission view vector (state proposed) and a descriptor, with `next_occ_id`, for every generated row of the list actually returned.
  - This is the write a fit-only rotation was missing (#2029, #606).
  - A failure of this write is handled inside the exit function, not by the generic exception handler.
- **If that write fails:**
  - Set a process-wide unproven mark. Each entry holds the store, the lineage, the emission descriptor, the output index and the row's digest. It lives at module level, so every engine instance and clone in the process sees it.
  - Compress output is unchanged on a failed write, including the survival fit.
  - Every later ingest in the process first retries the emission write inside a SAVEPOINT, then classifies. The mark clears on success.
  - A row today's classifier stores NEW carries `generated_unproven` if its full-entry digest matches a still-pending descriptor in this store and lineage, or its stored bytes carry an LCM generated marker. This holds whether or not a descriptor exists: P1 has no rank-4 binding proof.
  - After a restart the process mark is gone, but the stored-byte recognizer still flags these rows. It reads existing byte shapes; it adds no emitted bytes or carrier tag. A carrier's marker is its leading summary header.
  - The shapes, in precedence order, are: leading summary header plus `[Expand for details:`, objective scaffold prefix, overflow recovery prefix, LCM's full recall header inside `<relevant-memories>`, an exact tool-result stub, survival projection text or bounded-call notice, then user-only summary/scaffold/recovery parts joined after `"\n\n"`. Leading checks use the first text part for structured content. System rows are excluded; the bare recall tag and other mid-row markers do not match. Projection marks are the exception: LCM emits them inside a row, so they match anywhere in the text, and a row that quotes one (for example `lcm_grep` output) is flagged as visible doubt, never lost.
  - A user row carrying these marker bytes is stored and flagged, never lost. Stored NEW applies only where today's classifier stores: exact cursor evidence, DAG-verified scaffolds and verified recovery projections keep their existing skips.
  - P1f writes one-time merge `possible_replay_of` pairs (§3.8); per-ingest and tail relations remain deferred to P2 unless the P1 gate needs them (§5). P1c-2b does no DAG or descriptor lookup on ingest.
  - The recognizer reads the protected payload and the remainder it was protected from, so a generated row large enough for whole-row externalization is still flagged.
  - Accepted gaps: ledger off, `ledger.write_failed` (the savepoint rolls the relation back), not-ready or read-only stores, session-end tail stores (P1e), mid-row markers outside the joined rule, and the externalized form of the over-cap tool-result stub (an `[Externalized tool output: …]` reference, not a recognized shape).
- **Adoption.** The emission becomes adopted on the host's boundary signal (engine.py:4182, 4534) or when an incoming view anchors on it.
  - A host refusal or rollback (#1116, `record_rejected_compaction`, engine.py:2411-2424) sets it to refused. A refused emission is never a base and never adopted (L5-2), and the previous epoch stays current.
  - E7 is checked and logged at adoption.
- **Crash between the write and the host's ingest:** safe. The host never held an output that was not durable, so a summary or scaffold that comes back always matches its descriptor (E6, the #534 carrier shape).
- No ATTACH and no separate marker file.

### 3.4 Classification of an incoming view
#### 3.4.1 One evaluation order
No step reopens an earlier one.
1. Compute the digests and keys (pure, outside the lock).
2. Find the base and the anchored run (§3.4.2), then the head (§3.4.3).
3. Fix the strong placements:
   - the anchored run;
   - accepted rank-1 matches (eligible, inside the Window, consume-once);
   - accepted rank-4 matches.
4. Find candidates at ranks 2-3 and aliases, lineage-wide, applying the key-order vetoes (E2b).
5. Apply the Window and Order per gap (§3.4.4). Accepted candidates become placements.
6. Run PARTIAL for the rows still unplaced (§3.4.6).
7. Run rank 5 per gap (§3.4.5).
8. Everything left is NEW, with `possible_replay_of` when a candidate was rejected (E4).

#### 3.4.2 Base and the anchored run
- **Eligible records:** this lineage's retained vectors (2 ingest, 2 emission), excluding refused, retry-recovered and below-provenance-floor emission vectors. Emissions must also clear the lineage's recovered high-water mark, as in `emission_candidate` below. With no eligible record there is no run and the base is history.
- **Entry match:** two entries match when their identity digests are equal and no known key disagrees. Uid sets that are both known must be equal. Stamps that are both known must be equal, except on a stamp_unreliable lineage.
  - A generated entry whose observed stamp is not yet recorded has a missing stamp, so the host stamping it does not break the run.
- **The anchored run** is the longest run V[i..i+k-1] that matches R[j..j+k-1], over eligible records R and offsets j, with k ≥ 1.
  - Try the first stored-kind row, then the second only when no run starts at the first (A6). Never-stored rows before i are skipped; inside the run entries compare as recorded. Generated rows take part unchanged; do not split merged rows before the search.
  - Ties go to the newest record, then the smallest j, then the smallest i.
  - Each row needs a resolved occurrence or eligible descriptor and consume-once. An older uid revision cuts the run in `shadow` and `on`. `run_keyed` needs a positive stamp or eligible current uid in `on`; `run_unkeyed` requires both sides unkeyed with no known key disagreement. Otherwise cut with visible doubt. Descriptor binds use `rank4`, including C9's stamp intent.
  - The fast path (A12b) is the case j = 0 against the durable cursor. When the prefix chains are equal it is decided with O(1) ledger I/O, otherwise entry by entry.
  - An offset j > 0 is a sliding-window host (#1566).
  - An anchored run on a proposed emission adopts it.
- **The base** is that record R. With no anchored run, the base is the history: the lineage's kept bindings in ordinal order.
- **The previous vector** is always the newest ingest vector, selected independently of the run (A6, C11 iv).
- **All-restamp control (M14, #1511).** Plan `stamp_unreliable` only for occurrence-proven differing stamps on at least three distinct occurrences in one view: eligible current uid bindings in `on`, or identity-and-output-index matches to three distinct otherwise eligible emissions whose recorded `observed_stamp` differs. At least three distinct incoming rows must contribute proof; historical alternatives for one row cannot multiply that row's contribution. NULL emission stamps do not count. Differing stamps and identities alone never mark. Rerun classification once on the same snapshot with stamps missing; replace the first result, retain the mark and add both passes' counters. Strong binds still plan new `alt_stamp` observations; the writer-side cap remains a separate trigger.

#### 3.4.3 The head: one definition (L1-2)
The head is the ordinal from which this view may bind occurrences. Take the first rule that applies:
- **(h1) Anchored run:** the ordinal of R's first ordinal-carrying entry at or after j. When R's own entries after j carry none (an evicted emission's tail), use the emission's `next_occ_id`.
- **(h2) Full-history replay (#1674):** let m = min(3, kept occurrences); zero kept occurrences or fewer than m eligible view rows fails. Match the first m non-generated stored-kind view rows by identity, consume-once and strictly increasing ordinal, among the first 8 kept occurrences. Take the lexicographically earliest increasing tuple; its first ordinal is the head.
- **(h3) Keyed view:** only in uid mode `on`, the first eligible rank-1 match in view order sets the head when a second eligible match follows in both view order and ordinal. Evaluate eligibility before applying the resulting Window.
- **(h4) No head.** The view is anchorless. Ranks 2-3, aliases and rank 5 accept nothing, and every row with a candidate is stored NEW with `possible_replay_of` (Astra 1: without independent placement evidence, store visibly).

An alias, a stamp observation, or a rank-2, rank-3 or rank-5 match never sets the head.

Traces:
- **#1519:** X is stored at ordinal 10 with an alternate stamp, and the view has moved past X. The incoming X@alternate is either anchorless (h4) or lands after a head above 10. Either way it is stored visibly. The Window rejects it; it never sets its own head.
- **#1449:** a reused uid naming an occurrence before the head fails the Window, so it is stored with `possible_replay_of`.

#### 3.4.4 Window and Order, per gap
- **Gaps.** The placements cut the view into gaps.
  - A gap between placements p and q (in view order) has the ordinal interval (ord(p), ord(q)).
  - The leading gap's interval starts at the head, and the trailing gap's interval is open-ended.
  - A rank-4 placement has no ordinal, so the interval uses the nearest ordinal-carrying placement on each side.
- **Keyed reorder (Astra 9, L1-7).** If ord(p) > ord(q), both rank-1 placements stand, and the reorder is logged and counted. The gap's interval is empty, so nothing else is accepted in it.
- A candidate is **position-agreeing** when its ordinal lies inside its gap's interval and at or after the head.
- **Order.** Accepted candidates must strictly increase in view order. Compute the longest increasing subsequences of the position-agreeing candidates (O(n log n), forward and backward lengths). A candidate is accepted only if it lies in EVERY longest one (L1-3); the others are NEW with `possible_replay_of`. Accepted candidates become placements and split the gap further.
- **Units (L1-6).**
  - A tool segment is one unit, placed at its assistant row.
  - A split group is one unit, at its stored composite's ordinal.
  - A composite's parts must increase, and its remainder is placed right after its last part.

#### 3.4.5 Rank 5, per gap (weak)
- **Target.** The lineage's kept bindings (stored, migrated, ambiguous) inside the gap's ordinal interval, in ordinal order, minus the occurrences this view already bound and superseded occurrences. The previous vector for changed-slot pairing is the newest ingest vector, independently of the run (A6, C11 iv).
  - Aligning against history instead of one vector keeps dropped rows reachable across evictions (Astra 6, L2-2, #1573, #1547). Example: [A,B] → [A] → [A,A] → restart → [A,B] binds B to the stored B.
  - Superseded occurrences are excluded from rank-5 lo_d/hi_d counts. A slot matching one takes the revert path: NEW with `supersedes` to the current chain head and `possible_replay_of` to the matched row (L2-3; code deferred to PR 2).
- **Counts (Astra 10, L2-1).**
  - Definitions: n_d is the number of the gap's incoming slots with digest d. lo_d and hi_d are the fewest and the most of those slots matched over all maximum alignments (order-preserving, consume-once).
  - lo_d slots are REPLAY (weak, accepted).
  - n_d − hi_d slots are NEW.
  - hi_d − lo_d slots are AMBIGUOUS: stored with `possible_replay_of` at their view position. A tie never skips a row.
  - One canonical alignment, the leftmost maximum alignment, decides which slots get which label, and their ordinals. Its matched d-slots, taken in view order, are REPLAY up to lo_d and AMBIGUOUS after that. Its unmatched d-slots are AMBIGUOUS up to (hi_d − its matched count) and NEW after that.
  - Twins alone never create ambiguity. With base [x, y] and incoming [x, x, y], every maximum alignment matches exactly one x, so the leftmost x is REPLAY and the other is NEW.
  - For [p, q] → [q, p], the run first binds q at j = 1. The head excludes p, which is NEW with `possible_replay_of` (A5, `window`); rank 5 never reopens the run.
  - The number stored is never below the number of new rows (no loss), and never more than Σ(hi_d − lo_d) above it, all of them visible.
  - An identical run of unchanged length is matched in full by every maximum alignment. That is M2.
- **Supersedes pairing (L3-2).** The accepted matches (of any rank) cut the gap into sub-gaps.
  - When a sub-gap holds as many unmatched entries of the newest ingest VECTOR as NEW rows, they pair in order as changed slots: NEW plus `supersedes` (PR 2).
  - Otherwise nothing pairs, and each unmatched entry is a plain drop.
  - Rows dropped in older views never pair.
- **Computation and bound (Astra 12, L2-4).**
  1. Trim the common prefix and suffix (O(n)).
  2. Run one LCS DP over the core, with forward and backward tables. For digests that are unique on both sides, these give each slot exactly: lo_d = 1 when the slot is essential, and hi_d = 1 when it is possible.
  3. A digest repeated on either side adds two lexicographic DPs: the most and the fewest d-matches at maximum length.
  - The budget is B = 4,000,000 DP cells per ingest, counted across all gaps and DPs.
  - **Over budget, the gap takes the visible fallback:** its slots with a candidate in the target are stored with `possible_replay_of`, and the rest are NEW. Each fallback is counted.

#### 3.4.6 PARTIAL, in both directions (A3, widened)
**Shapes:**
- An incoming composite whose parts are stored: bind the parts as `composite_part`, and store only the remainder.
- A stored composite whose parts arrive separately: bind them as `split_part`, with a composite relation (#1506).
- A Hermes merge-append (R, then R+N1, then R+N1+N2): store only the new tail, so the copies never grow quadratically.
- **Host-rewrite replay (I1, after R1 and the existing user rules):** Arm M recognises an assistant's
  single-newline fold of at least two unconsumed same-session assistant rows, anchored to the first
  part's host stamp, with only user rows between parts and the last part stamped strictly later than the row. Arm S recognises an unstamped whole todo
  snapshot equal to a stored snapshot or a stored composite's leading scaffold span, only when
  the view or this session's store contains a stamped user prompt. M consumes its parts; S consumes nothing. Every incoming byte is already reachable in that session's
  stored parts (apart from M's fixed separator); no durable content is removed or overwritten.
  Ambiguity or a full 64-row M scan stays new. S reads at most 10,000 newest todo rows.
  Optional read failures keep the candidate new and preserve proven rewinds. Both arms track
  replayed host objects for later in-place changes, without superseding their matched stored rows.
  That memory holds 16 entries shared with stored-row notes; a replay entry evicted by 16 or more
  later distinct notes no longer sees its object's in-place rewrite (#2476, P3, synthetic only).
  Controls preserve new stamps, missing parts, tool barriers, double-newline separators, consumed
  parts, ambiguous anchors, foreign sessions, changed items, suffix text and stamped TUI snapshots.
  Proof: `tests/test_host_rewrite_replay.py`; this is synthetic proof, not a live-host gate result.
- **An emission merged with a host row** (#1446, #1961, #534): a row that begins or ends with an emission's generated text, at that emission's output index, is split. The generated part binds to its descriptor as composite_part, and only the remainder is stored, in the row's own role. Summary text is never stored as user content.

**Guards.** Each shape applies only when all five guards hold; otherwise the row is NEW plus `possible_replay_of`. A same-stamp prefix part follows the same rule.
- (a) A donor part is witnessed by one of:
  - the composite's stamp;
  - a usable stamp observation of it;
  - an eligible rank-1 uid (this covers a same-uid extension whose stamp changed);
  - a **retained-prefix witness** (Astra 7, #545). The newest ingest vector (selected independently of the run) holds the donor at this slot in the immediately previous view. The slot's left neighbour is placed, or the slot leads its gap at the head. The composite begins with the donor's exact bytes. This covers the unstamped merge-append: each step stores only the new tail.
  - Neither NULL equality nor the candidate's own stamp witnesses a part.
- (b) The parts are back-to-back rows in one view run, with nothing between them.
- (c) The decomposition is unique and ordered, and uses each stored row once.
- (d) No part is reserved as its own occurrence (B-ID-1).
- (e) No rank-1 or rank-2 key disagrees.

**M2 (decided, extended).** An unkeyed row re-sent identically in place, with the run length unchanged, cannot be told apart from a replay without host keys. It is REPLAY.
- The same holds for identical re-growth after a shrink (A6), #1566's all-identical sliding window, and an all-identical unkeyed overlap in migration or a full-history replay.
- It is a disclosed limit for hosts without uids or stamps, the ACP and editor paths. Class D closes it (host uid), not guessing: storing instead would duplicate on every plain replay.
- It is measured on the ACP-driven cells (§5).

### 3.5 Pending session-end tails (A9)
A tail exists because the store hit SQLite busy at session end. The ledger is in the same file, so it cannot take the tail at that moment either.
- **Decided tails (PR-A):** a busy append at session end queues the filtered, protected rows and freezes their pre-protection ledger entries, stamps, remainder digests, salt and lineage in memory. The head is resolved at retry from `after_store_id`: the maximum kept ordinal of this session at or before that store id (its logical last row; the physically last row can be an earlier insertion), else no ordinal floor. Only a tail whose rows end the host view is decided this way: a tail whose rows are not the view's last rows (an insertion before already stored rows, or an append followed by view rows that are filtered and not stored) freezes no ledger evidence (counted `tail.queued.inserted`), so it keeps positional matching (`fallback.no_ledger`) and writes no bindings, and its rows wait for an exact re-bind (P1g). Queueing adds no ledger reads (engine.py:8680-8715).
- **P1 hybrid rule:** the target is the session/conversation's store-space window after `after_store_id`, bounded by the tail length. Its leading rows are REPLAY in order. A row with exactly one binding (kept or `composite_part`) must agree on identity and stamp (or a recorded stamp observation) and, unless the queued row carries a host stamp (never a remainder), be above the head/last matched ordinal (a stamped row is the same message wherever another view placed it; the floor keeps unstamped twins out), and have no disagreement between two known uidsets. A remainder matches only `composite_part`. Unbound or multiply bound rows use today's protected `_pending_row_identity`; a foreign conversation stops the walk. This preserves store.append and S3 replay coverage (engine.py:11310-11389, #1440 item 1).
- A read-only pre-trim removes the already committed prefix before BEGIN; a fully covered tail takes no write lock. Otherwise one `ingest_atomic` transaction re-matches, appends the suffix and writes bindings, with no vector. Ledger off, absent frozen evidence, an unready ledger or a changed salt keeps positional matching in that same transaction and writes no bindings. Salt and persisted lineage come from the tail's own store (engine.py:11321-11327, 11573-11589).
- `possible_replay_of` remains deferred to P2 unless the P1 gate needs it (§5). The retry discloses `ledger.tail.retry.candidates_unmarked` for stored suffix rows whose identity appears in the bound window; it does not yet mark those rows.
- **Cold tails (PR-B):** ANY Exception in the frozen run before the append point, including a locked reconcile count/tail read or deferred evidence (#1805), queues a deep copy of the raw host view, recording its Hermes home and deduplicated by store/home/session/conversation/view and counted by exception type (engine.py:7076-7080; shared queue engine.py:11282-11295). A retry takes the current-session route only while the same store and Hermes home are bound, the session and normalized conversation agree, and that binding stores rows. An ignored or stateless binding takes S3, keeping stamps on for the current session.
  - The same-session retry first compares the stored prefix with the view, including known stamps: a fully covered view adds nothing and the next ingest reconciles its cursor. Progress after the end means a committed ingest that stores rows (`went_on`), or a zero-row ingest (`went_on_noop`) while the identity prefix still matches with stamps off. Only cold tails bound to that store/home/session are marked; a retry marks only earlier queued ends (engine.py:7094-7101, 11414-11444; #2205). After progress, the view can be older than history, so retry takes stamps-on S3. Otherwise cold-start ingest runs with session-end replay proof disabled and no vector; ignore patterns and protection run once, and the next ingest reconciles.
  - **D-n single-conflict keep (#1838, part of #2206):** before the cold start, find exactly one identity-matching user row with differing known stamps and no stored `alt_stamp` or `carried_stamp` relation. Host uids do not disable this rule. After ingest, keep the tail if that occurrence is still unplaced, count `ledger.tail.cold_unmatched` and warn once. Placement searches the tail's own store/home/session and normalized conversation, paging through all rows. The placement search checks the drain deadline after each page; an unfinished search keeps and counts the tail. On stamps-off S3 (D2), append the absent suffix once, then keep only an unplaced conflict; an occurrence already placed in that session/conversation covers the tail without a count or warning. This applies to the engine's own `/new`, other-session and sibling retries (engine.py:11445-11548).
  - S3 compares the prefix inside one `ingest_atomic`: a covered view (including a longer store) adds nothing, a shorter matching store gets the suffix, and a mismatch keeps, counts and warns once. A tail detached from the engine's store or home takes S3 under its recorded home and store with stamps on; a closed store keeps it pending and counts `ledger.tail.cold_store_unbound` (#2210; engine.py:11417-11427; prefix_matching.py:314-363). Retries never finalize lifecycle state. Non-busy exceptions count `ledger.tail.retry_failed`, warn with their type and allow later tails to retry; busy errors and interrupts defer. A warm retry committed before an after-commit exception or interrupt is removed (#2202; engine.py:11589-11614).
  - **Known limits for P1:** an **undo-and-resend after a busy session end** (case 1 or F1) kept by D-n stays pending, counted and reported at exit (at engine shutdown or a normal interpreter exit; see M9 for `os._exit`); this is not a pass of “0 loss”. P1 parity and crash cells exclude **undo-and-resend after a busy session end** by name. An ignored row no longer hides #2247's single stamp conflict: the retry skips only rows matching the configured ignore patterns, on either side, so the tail is kept, counted and reported at exit like any other D-n conflict (#1838). LCM's own placeholders in the view still hide the conflict (#2474). Storing the earlier occurrence visibly with `possible_replay_of` is P2 work unless the P1 gate needs it (§5). A single store-newer restamp also stays pending until exit. With no later ingest (case 1), two or more stamp conflicts can still be lost as today; on the identity-matching no-op-ingest route they are kept and counted. A rewritten view after progress may remain pending rather than append undone rows after later ones. Unstamped rewrites still cost duplicates, never loss (#2203): a resumed engine's rewrite followed by the ended engine's exit drain can store the view again, as can a rewrite after a cold-start retry. Under an ignored or stateless same-session binding, a differing known stamp keeps the view and its absent suffix pending. The stamps-off single-conflict rule is limited to the user-row shape above; a detached tail always keeps its stamp check.
  - An off-current S3 end with a recorded normal conversation and no bypass lineage also queues the raw view on a busy prefix read, recorded-prefix row probe or suffix append, counts `ledger.tail.busy_at_end`, warns and returns before lifecycle finalization (engine.py:5184-5199, 5206-5239, 5297-5309; prefix_matching.py:157-176). Retry uses dedicated S3, with stamps off unless detached, without re-entering the end queue or finalizing. Bypass-lineage ends remain excluded: a busy read leaves the append-versus-bypass route undecidable.
- **P2:** the tail goes through §3.4, with the frozen head as its head and the history after it as its target.
- **M9 (re-ruled).** The loss window needs all three of:
  - busy at session end;
  - busy again at every later retry (the next start, the next end, a sibling bind, and the 5 s shutdown drain);
  - then process death or a busy exit.
  - On a host that leaves through `os._exit` without calling the engine's `shutdown()` (the Hermes gateway until NousResearch/hermes-agent#87328), neither the shutdown drain nor the interpreter-exit (`atexit`) drain runs, so nothing is retried or reported at exit. A tail kept by the last busy end before a stop gets no retry in that process; only its queue-time warning, which names the session, reports it (#2253).
- Only a tail kept on the single unexplained user-conflict shape reports "stamp conflict" at exit; other pending tails retain the passed reason and whole-view count. The keep marker is cleared before each cold retry and set only at a qualifying keep, so a later busy retry cannot inherit the exclusion. The conflict count pages the session/conversation once and matches occurrences with Counters: stamped rows first by identity and stamp, then untimed rows by identity from the remaining stored copies. D2 stores the absent suffix before keeping the conflicting occurrence; stamps-on S3 still withholds that suffix. The exact count takes the tail store's write lock without waiting and checks the drain deadline before each page; a busy lock, expired deadline or read failure retains the passed reason and whole-view count (engine.py:11623-11674; maintenance_scheduler.py:425).
- Recovery happens only through a host resume of that session; `/new` does not recover it.
- Accepted and disclosed, with no sidecar journal. Every busy-at-end event and every drain failure is logged and counted. Outside the named undo-and-resend-after-a-busy-end exclusion above, any drain failure during the parity audit fails the gate; it is never relabelled as deferred (§5). A tail pending at such a hard exit is an M9 hit: the audit attributes it to #2253 by its warning's session id and the session's missing rows, and it fails the gate like any other M9 hit.
- **M10. Rows the host kept in an abandoned compaction child (#2624; recovery is opt-in from v0.30.1, off by default).** With the host's
  rotating compaction (`compression.in_place: false`), Hermes v0.21.6 to v0.23.1 resume the conversation's first
  session after an ACP restart and abandon the child chain (NousResearch/hermes-agent#148047). The host writes each
  row of a turn to its own database as it happens and calls the per-turn hook once at the end, so a kill in the
  middle of a turn leaves that turn's rows (the user row, any tool-call message and tool results written so far, and
  the reply if it was written) only in the abandoned child. At the next start of that conversation, LCM-X walks from
  the bound session through ended compression sessions to every unended leaf, skips branch, delegate, reset and tool
  sessions and any session matching an ignore or stateless session pattern (with everything below it), keeps only leaves under which its store holds this conversation's compaction proof or rows, and skips
  every session on the path to the host's own compression tip (a host that can still adopt a leaf is left to do so).
  It reads each leaf with the host's own reader, proves the leaf's prefix against that leaf's durable compaction
  proof on the strict path only (no native, scaffold-only, merged-row or replaced-tail outcome), and appends exactly
  the rest, under the leaf's own session id and the conversation's id, in one store transaction that re-checks the
  proof and the conversation's reset first. Recovered rows pass the normal ingest protection and carry one metadata
  row each, `host_row_recovered:<store_id>`, which nothing in the product reads. The work runs on a background worker
  once per process per bound session, never on a turn; it is off by default because of known issues in #2624 and #2042.
  `host_row_recovery_enabled = true` (`LCM_HOST_ROW_RECOVERY_ENABLED=1`) enables recovery, catch-up and the ingest guard together. It does not bring
  those turns back into the model's view (#2626). Named limits, each counted (`host_row_recovery_counts()`):
  - a conversation that is never loaded again keeps those rows only in the host's database;
  - rows the host's reader does not return (inactive rows, a background-review harness turn and the reply after it)
    are not recovered; rows it rewrites are stored as it returns them (a bare `[tool]` marker is blanked, user and
    assistant text loses edge whitespace);
  - a leaf without a strict proof stores nothing, logs one WARNING per process (`LCM host-row recovery unproven`),
    and is read again at each start; this includes a leaf whose last compaction the host never persisted as a
    rotation (nothing of such a leaf is missing);
  - a suffix with an ignored row, an orphaned tool result or a damaged tool group stores nothing for that leaf;
  - a child bound later by its exact id without its conversation key (a CLI resume by the child's id, a TUI lazy
    resume; not ACP or the gateway) is bound into a new conversation named after the child, and today's cold ingest
    stores the child's whole list there, copies of rows already recovered included: surplus, never loss (#2630);
  - a child that LCM-X never bound, and hosts and transports other than the tested ones.
- **Unended sessions whose turn failed (#2042; catch-up is opt-in from v0.30.1, off by default).** On Hermes v0.23.1 a turn that fails (for
  example, provider retries run out) or is stopped before or while its reply streams keeps the user row, appends the
  host's failed-turn notice (an assistant row with `display_kind = 'failed_turn'`) and returns without the per-turn
  hook. Desktop sessions never receive a session end; the next host start reaps them. If no later turn completes in
  that session, LCM-X received none of its rows. At a later foreground session start on the same profile, a background
  job (at most once per process, store and home every 10 minutes, never on a turn) reads the host's database
  read-only and stores such a session when all of these hold:
  - it is top-level, not a `subagent` source, not a compression ancestor, on the same profile, and not the binding
    session;
  - its last active row (ignoring `session_meta` and `system` rows) is the failed-turn notice, at least 10 minutes and
    at most 7 days old, and no older than this home's activation marker (`unended_catchup_since:<home hash>`);
  - LCM-X holds no row for it, it is not a fork child, not bound in this process and not matched by an ignore or
    stateless session pattern;
  - the host transcript is unchanged across the read (row counts, ids, the boundary and `transcript_revision`), has no
    compacted or inactive rows, no `session_meta`/`system` rows and no ignored message, every tool call is answered
    exactly once before the next turn row, and it has at most 500 rows.
  It stores the rows through the same append path as #2624, under the session's own id, in one transaction that first
  re-checks that the store still holds no row for it; each stored row carries `unended_turn_recovered:<store_id>`,
  which nothing in the product reads. This is off by default; `host_row_recovery_enabled = true` (`LCM_HOST_ROW_RECOVERY_ENABLED=1`) enables it and the ingest guard. Named limits (skips of
  a session the job reads are counted in `unended_catchup_counts()`; sessions the query excludes, such as a failure
  older than the marker, and sessions no later start reaches are not):
  - forward only: a session whose failure is older than the profile's first catch-up job is never stored (operator
    repair: #2652);
  - a first turn stopped during a tool round ends without the notice and stays deferred (#1623; #2653);
  - a failed session with no later foreground session start on its profile within 7 days stays only in the host's
    database;
  - a session with a partial tool batch, a `session_meta`/`system` row, an ignored message or a host change during
    the read is skipped (and read again at a later job);
  - each job reads at most the 64 newest eligible sessions; recovered sessions and sessions skipped every time keep
    their slots for up to 7 days, so with more than 64 such sessions on one profile in that window the older ones are
    not read;
  - a candidate whose read or store raises is counted (`worker_error`) and skipped; the job continues with the next;

### 3.6 Migration and rollback
- **When:** every ready foreground ingest probes its own session for unbound rows above the store mark, including pre-ledger, failed-ledger and older-reader writes.
- **Base (L4-1):** at P1, only the current session's unbound rows above the examined-through store mark. Ancestors, carry ranges and lineage-wide alignment are P2.
- **P1, binding only.** Today's code classifies the view, and its decisions take effect.
  - P1g pairs a unique (canonical host stamp, salted identity digest) on both sides, with identity-anchor agreement, no aliases and no positional walk. `_pending_row_identity` (engine.py:11271) is the separate positional tail comparator, not this matcher.
  - It binds only its own exact copy, never a neighbour's copy set (#588's P1 half), another session's row, an already bound row in any lineage, or a row at/below the mark. The single identity digest is already pre-redaction (engine.py:7334-7343, 7357; persisted at 7509); no new digest is added.
  - **Named limit for v0.30.0 (#588, unstamped rows; the fix is v0.30.x):** on a host that sends no stamps, a later byte-exact copy set left by an older bind defeats the replay match, so every fresh bind stores the replayed history once more. At the default ledger setting every extra copy is linked `possible_replay_of` to an earlier stored copy of it (the original, or an earlier extra copy once the original is taken; P1h cursor-0 links, #2305), so it is visible and attributed, and each bind adds exactly one copy of the replayed history plus its new rows, never compounding within a bind. v0.29.0 behaves the same. Pinned strict-xfail: `test_unstamped_fresh_bind_over_a_copy_set_stores_only_new_rows` (tests/invariants/test_issue_588_own_copy_bind.py).
  - It leaves every other row unbound and inserts no message rows. Protected bytes, name-only tool results (#1232), twins, unstamped rows, anchor disagreements and crossed pairs are counted as residuals; crossed pairs are dropped individually. `ledger.rebind.residual` is a per-ingest count of this session's unbound rows above the mark that the ingest did not bind; it repeats on each ingest until the mark advances. A failure, the too-large memo or a `no_view` retry leaves the mark behind; while the memo holds, the probe re-counts those rows on every ingest. More than 4096 candidate keys (keys with an entry that the ingest neither stored nor matched to a row that already has a binding; #2254) sets a per-store/salt/session too-large memo and leaves the mark behind. Entries matched to a bound row are not planned, so they no longer appear in the `skipped` counters. The other counters are `ledger.rebind.{runs,bound}`, `ledger.rebind.skipped.{ambiguous,anchor_disagree,unstamped,already_bound,crossed,too_large}`, `ledger.rebind_failed`, `ledger.store_mark_advanced` and `ledger.respaced`.
  - A later ordinary ingest advances the mark to max(old mark, session top, newly stored ids) after a successful examination, including residuals. Ordinary rebind failures roll back only the nested savepoint, restore the schema flag and count `ledger.rebind_failed`; busy, cancellation and owner failures propagate. Lineage-wide rank-2 candidates and per-ingest `possible_replay_of` are P1h/P2.
- **P2.** Migration runs the §3.4 classifier with this base. Ranks 1-4 are the anchors, including persisted legacy-proof emissions as rank-4 descriptors, and rank 5 runs between them.
  - Misfits and ties are stored with `possible_replay_of` and tagged `migration_residual`. The doctor counts them, and that count is the #758(a) metric (L4-6).
  - An all-identical unkeyed overlap is the M2 limit.
- **Rollback detection.** The lineage marks (§3.1 item 6) record its max store_id, the legacy proof digest, and its max DAG leaf id.
  - A mark that changed behind the ledger's back means an older reader wrote this lineage.
  - P1g re-examines own-session rows past the store mark; P2 instead anti-joins all unbound rows, including earlier residuals (§5a). Rows already bound are fixed anchors; the §3.1 insert rule places the rest; a new vector and new marks are written; epoch 0 is untouched (L4-3).
  - Writes to other lineages never trip it.
- **Legacy identity-only writes (Astra 8).** An older reader can add an alt_stamp relation or backfill observed_at without changing any mark. So on every ingest the classifier reads the legacy identity relations of its candidates (the alt_stamp relations and the reconcile.py:964-968 aliases) as observations with source `legacy`. No mark is needed for them.
- **Re-upgrade (#534, L4-9).** A summary that an older reader published is read as a rank-4 descriptor when that reader persisted its proof. A memory-only legacy proof leaves no descriptor, and the replayed summary is stored with `generated_unproven`. That is visible, and disclosed.
- **Disclosed residual (#758(a)):** a redaction-policy change before the first ledger ingest leaves a one-time visible duplicate.
- **Disclosed, not counted:** the store mark is per lineage while the probe is per session. When a compression child advances the lineage's mark past its parent's S3 tail written after rotation, a later foreground ingest of the parent does not re-examine those rows; P2's anti-join does.
- **Rollback is a supported path** (docs/process/schema-changes.md:14-18; invariant I5). From v0.30.0, a rollback to v0.29.2 loses no rows and has one named duplicate (#2552): a tool result that Hermes saved to a file, which v0.30.0 stores in full, is stored once more with its tool call the first time v0.29.2 replays that history. The copy is not linked to the first one and does not grow.

### 3.7 Other insert routes and state
- S3 is the session end for a non-current session (prefix_matching.py:157-196, 314-363). At P1 it writes no bindings or vector; a later foreground ingest of that session can re-bind its exact copies unless another session of the same lineage has advanced the store mark past them (§3.6). P2 uses the shared classifier.
- The process-local carrier seen/retired ledger, capped at 256 (identity_anchor.py:57), becomes `emissions` rows.

### 3.8 Lineage (A8)
- **Key.** A lineage's key is the persisted host_uid key `<home_tag>:<root>` (host_uid.py:77).
  - It is fixed per session at first resolution and never re-derived.
  - The ledger key lookup already bypasses the legacy cache (host_uid.py:83). The separate partial-chain cache read at identity_anchor.py:80-82 and written at :113-114 remains deferred to P2.
- **Provisional lineage.** While the key is unresolved, writes go under a provisional session-scoped lineage P. Once a resolved or persisted key L is known and P has bindings, views or emissions, P merges into L at the start of the ingest transaction, before emission retries and the cold cursor, in its own savepoint (L4-4, Astra 11):
  1. Re-read L's key, marks and view_seq inside the lock.
  2. At P1, pair kept P and L bindings by equal non-NULL stamp and identity_digest, consuming L matches once in P ordinal order. Keep both stored rows and write `possible_replay_of` from P's copy to L's. Unstamped digest twins get no relation and are counted.
  3. Give each distinct non-NULL P ordinal a fresh ordinal after L's max, in P's order; occ_ids, refs and relations are unchanged, so UNIQUE (lineage, ordinal) holds. Re-key bindings, observations, emissions and vectors; keep the newest two vectors per kind. view_seq is store-global, so P's newest becomes L's cursor when it is newer.
  4. At P1 this is a no-op: legacy `host_uid_bindings` retains its own key. Canonical uid/revision merging moves to P2.
  5. Keep L's max_store_id (P1g re-scans once), coalesce L's legacy_proof_digest and max_leaf_id with P's, and keep stamp_unreliable if either side has it. Merge emission_recovered by numeric maximum and record `ledger_meta['adopted_from:' + P] = L` (the #1520 record). Lineage merge leaves message ownership unchanged.
- **Publication ownership (#1250).** A gateway leaf can take ownership of a session's own eligible provisional rows in the same
  transaction as the leaf and frontier. A store-complete leaf covers or proves an exclusion for eligible provisional rows
  before the frontier passes them. `LCM_IDENTITY_ANCHOR=0` and placeholder leaves made only of replies to ignored messages
  keep the earlier behavior, where skipped provisional rows stay in their original conversation. Any non-delegate window
  can get `session_owned_by_other_window` when all conflicting rows belong to the session and one other conversation with a
  lifecycle record owns them. For a window bound to a recorded rotation predecessor, the check also includes rows from
  that predecessor chain. A `reowned_session_rows:<session>`
  receipt records the exact transferred store IDs for the original session-id binding. A returning session-id window treats
  validated receipt rows as its own for host UID recognition when enabled in mode `on`. Equal timestamps prove only the receipt's ordered prefix,
  and conflicting UID bindings can veto a pair in `shadow` and `on`. In every UID mode, a receipt or provisional proof
  can require ingest to re-store a whole tool group, including its opening call, when it cannot prove a held result.
  A new result may still join an unanswered call already owned by the receiving conversation.
  After a re-own, a new result can be stored in the returning conversation while its call stays with the gateway.
  In the tested shapes, one such orphan stayed constant across six cold restarts. The live turn's host view still
  carries the gateway's call, so the model sees the result. When the call is absent, provider-facing assembly drops
  the orphan, and consecutive assemblies with the same rows emit the same prefix.
  The full result remained in the session store and was retrievable by recall after two more restarts.
  The returning window's compaction refuses the mixed view as a designed back-off for gateway-owned rows.
  It refuses the same way when there is no orphan.
  On a stamped provisional handoff, the result stays with the gateway and the call stays with the session-ID window,
  each stored once with one constant orphan.
  Across six cold restarts, a returning window's own receipt-backed compacted replay added no rows. After rollback to v0.30.4,
  an unstamped replay of the returning window's compacted view can still add a copy on each restart.
- **v0.30.5 known issue (#1250).** When two windows share a session, cold replays can store unstamped rows
  again, one copy per unstamped retained or later row. The first two restarts can also store up to two
  copies of tool rows with their original stamps. The short-tail probes measured 1 to 6 extra rows
  per cold restart with no loss. Keep one window per session until #3128 is fixed.
  The `two_window_replay_copies` check in `/lcm doctor` or `lcm_doctor` counts unstamped repeats and exact stamped copies. A genuine new
  message that repeats earlier text without a stamp or host UID can also be counted.
  The check scans at most 20,000 in-scope rows, the most recently written sessions first, and reports a partial count past that limit.
- **Failure and restart.** Ordinary merge failures roll back only the adoption savepoint and count `ledger.lineage_merge_failed`; without a persisted key the batch stays under P. Busy errors, cancellation and owner integrity loss propagate. The per-store/salt/session memo is set only after COMMIT. Late adoption appends P's ordinals and counts `ledger.lineage_merge.late`; it never discards stored history.
- **Fork child.** It starts a new lineage. The parent link by occ_id moves to P2; while the parent lineage is provisional, that link will stay provisional. A missing named non-fork parent stays provisional and never becomes a root (L4-8).
- The host's view model is not declared (M7).

### 3.9 Readers (A5, A12a)
These ship with the P2 flip:
- **The doctor reads the ledger.**
  - Per session, it reports counts and lists of the ambiguous, possible_replay_of, supersedes, generated_unproven and migration_residual rows.
  - It also reports the counters: cost fallbacks, re-spacings, stamp_unreliable lineages, keyed reorders, anchorless views, and busy-at-end events.
- **The compaction source mapper** resolves sources through occurrence bindings, lineage-wide, for ledger-era rows.
  - **A split_part group is indivisible (Astra 2).** The chunker never cuts inside one: a leaf's source range holds all of a group or none of it. The group's stored composite is claimed only by the leaf that holds the whole group. The exact-ID frontier checks stay as they are (E7).
  - This closes #2029, #1402 and #553's split half.
- **Other readers** (assembly, recall, grep, expand, embeddings) treat marked rows as ordinary stored rows at v0.30.0. Nothing is hidden or deduplicated, and M3 bounds how many there are.
- `store_complete` coverage moves to a ledger reader after the gate.

## 4. Child map (every child of this design; the closing phase in brackets: P1 and G ship in v0.30.0, P2 in v0.30.x, r3.8)
| Class | Mechanism | Issues | Fixed by |
|---|---|---|---|
| A | Evidence not atomic with rows | [P1] #574; #1440 item 1 (the P1 tail rule, done; the issue stays open in v0.30.x for the rest; items 2, 3, 5, 6 split out as non-identity); #1451 item 4 (the issue stays open in v0.30.x for the rest); #534 residuals (the atomic exit write); #1805; #2205 (zero-row progress); #2210 (tail store/home ownership); #1815; #1904 item 1 (items 2-5 are test hygiene, folded into #1451's tests). [P2] #1506; #1508 (needs carried_stamp reads); #1978 (reader stamp; moved to v0.30.x on 11-07) | §3.2, §3.3, §3.5 |
| B | Cursor or proof lost on restart or rotation | [P1] #758(b) (the issue stays open in v0.30.x for the rest); #1880 (host-preserved cleanup; the P1 coverage closes in v0.30.0, and the issue stays open in v0.30.x for its latency Part A); #2305 (a mid-history insert re-stores unstamped rows at cursor 0; P1h links them with `possible_replay_of`); #1286 (cleanup proof); #2163 (cold tool-group boundary); #1523 (recovery-emission binding); the #1328 regression family (the durable-cursor fast path). [P2] #545 (the retained-prefix witness); #2124 (a cleanup proof that counts distinct identities publishes a list short of a repeated turn; a loss on hosts that send only new messages, a #1286 follow-up); #1838 (rank-3 scoping, unkeyed definition); #2029 (§3.9 mapper; its exit write is P1); #588 (own-copy binding is P1; alignment is P2) | §3.1, §3.3, §3.4.2, §3.6, §3.9 |
| C | Unkeyed rows decided by position or content | [P1 limits] #1838 and #2206 (D-n cold-tail keep, §3.5); #2203 (unstamped cold rewrite); #2247 (the ignored row no longer hides the conflict: the tail is kept and counted (P1); storing the earlier occurrence is P2). [P2] #7; #1037 (the identity anchor takes a same-text, same-second turn with a new platform id as a replay after a cold restart: a loss); #2197 and #2259 (possible losses decided by position; the classifier is the fix); #1525; #2172 (a cold restart takes a new tool call and result as a replay of an identical compacted-out pair; the Window stores them NEW; needs a host that reuses tool-call ids); #1566 (anchored offset; the all-identical window is the M2 limit); #1446; #1967 (rank-3 stamp veto; the engine.py:7835 before 7916 ordering hazard); #1451 item 3; #1674 (h2); #1563 (ordinals); #1573; #1547; #607 (multiplicity and legacy twins); #1519 (h4 and the Window; a v0.30.0 named loss limit, §5); #1133's default-chunk replay cell (from #1208) | §3.4, E2b, E5b, E5c, §3.6 |
| D | Host-uid evidence ignored or misused | [P1 tables, P2 rules and uid `on`] #1836; #1837; #1869; #1179; #1428; #1449 (Window on rank 1); #1512; #1520; #1922; #1924; #1795; #1451 rewind variant | E5 rank 1, E5a, §3.1 item 2, §3.2, §3.8, M16 |
| E | Identity drift from transforms | [P1 digest, P2 aliases] #758(a) (one-time residual disclosed); #1836-#1838 (pruned outputs); #588 stub-vs-raw alias. #10's spillover half is fixed by #739 (merged 10-28; keep its test) together with #2521's fix (v0.30.0-rc4): #739 alone stored the tool call and result a second time on the first replay after an upgrade from v0.29.2, which had stored the marker bare, while the saved file still existed (keep tests/test_issue_2521_spillover_upgrade_replay.py and its v0.29.2 store fixture). Its Windows CRLF half is split out as #2046 (same class, P2) | §3.1 salted digest, E5b aliases |
| F | Composite and carrier claims | [P2] #1506; #1508; #849 (after a restart before the reply, a composite of the unanswered prompt and the next one beside the next prompt's own row; sibling of #1508); #2032-F1; #2032-D1; #1003 (rank-4 stamp veto); #1961 and #1446 (emission merged with a host row); #1402; #553 (coverage guard; close as fixed by #581 if a real-host reliability run compacts cleanly); #606 (P3 note: fixed via E6 once §3.3 lands); #923 (now visible: supersedes may target a generated entry, plus possible_replay_of; eliminated only by class D); [P1, closes at rc1] #2378 (a post-compress prompt's stamp transfer; its "625" residual, a todo snapshot merged with the next prompt after a resume, is #2488, a named surplus limit in §5) | §3.4.6, E6, §3.9 |
| G | Admission: rows never offered to ingest (NOT fixed by the ledger) | [own children, in parallel with P1] #1931 (delegated-child sessions bypassed, bypass.py:151-163); #2042 (after its measurement split: children go to #1931; the top-level part is P1, moved to v0.30.x on 11-08 by the rc1 triage, a named loss limit in §5 with no pin); #1250 (ownership; its lineage half is §3.8; moved to v0.30.x on 11-07); #2070 (children of an excluded session stored on the clone and prototype routes, a surplus; moved to v0.30.x on 11-08, a named limit in §5); #2071 (a delegated child's shortened tail anchor after a failed pre-compaction store, cases (a)-(c) of the issue); #2482 (a delegated child interrupted before it finishes, by a kill or a clean host exit, kept no rows: it is now stored each time the host hands over its list, at the start of each turn and before every model call; the residual while its tools run is a named loss limit in §5, #2483) | Separate gate children, own PRs |

- #1451 items 1-2 are done.
- In v0.30.x and tied to this design without a child row: #2058 (the P2 phase issue), #2211 (a P1 lineage follow-up: index lookup for long lineages), #2285-#2288 (P2 classifier work), #2290 (the recorder's payload generation for bounded copies). #1993 is the tracker.
- #2029's exit half (P1 fix 3: a survival-fit exit write, in place and on rotation) is pinned by tests/test_issue_2055_emission_restart.py (`test_failure_then_restart_gate` and `test_no_proof_exit_restart_gate`), which close it in v0.30.0; the issue stays in v0.30.x for the mapper half. One rotation shape stays a named limit: a held fit-only rotation writes no commit proof for the child, so a cold re-send into the child stores the predecessors' rows again. From v0.30.0 each such copy is linked `possible_replay_of` to its earlier row across the recorded rotation chain (`rotation_predecessor_session`), so the surplus is visible; the one row left unlinked is the re-emitted summary marker, which has no stored original. The store growth stays open under #2029 (tests/invariants/test_issue_2029_rotation_chain_links.py). The link pass reads the chain's earlier rows under the ingest lock. In a bench of a 32-hop chain with a 2,000-row re-send, the lock is held 272 ms (p90) and 279 ms (p99), against 183 ms and 184 ms without the chain. Total ingest time is 1.58× v0.29.2-rc1's (p50) on this single bench shape; that is a reported value, not a §5 gate result (§5's 2.25× tripwire applies to the lock-hold ratio over its interleaved runs). Ordinary per-turn appends do not read the chain.
- Milestone items outside this design, each with its own issue and PR: #1650, #1652, #1656, #1666, #1898, #1959, #2045, #2048 (lifecycle frontier after end, reset and resume), #752, #1753, #2064, #2066, #2073, #2083, #2087, #2109, #2110, #2116, #2118, #2119, #2120, #2123, #2134, #2173, #2174, #2184, #2191, #2237, #2253 (§3.5 M9), #2254, #2256, #2258, #2272, #2273, #2274, #2275, #2293 (re-scoped to r3.7: it reports the lock-hold ratio against the 2.25 tripwire, and the busy bar is the lock gate; not a dependency of #2055), #2306 (delegated-child pre-compaction store, class G scope). #2055 is the P1 phase issue.
- Not product shapes:
  - #824 is an instrument artefact (see #861).
  - #1328's point fix stands; its regression family is in class B, and its test is kept.
  - #491 is out of scope (redaction).

**Regressions.** Every child gets a regression that fails on v0.29.0, or is strict-xfail there.
- Cold-tail regressions live in `tests/invariants/test_p1e_cold_tails.py`: #2205 `test_ingest_that_stores_nothing_after_the_end_is_not_progress`; #1838/#2206 (the D-n keep; each of these fails with the keep disabled) `test_resumed_engine_resend_keeps_the_earlier_cold_occurrence`, `test_store_newer_restamp_stores_missing_rows_and_keeps_the_tail`, `test_repeated_retry_of_a_kept_conflict_adds_nothing`, `test_kept_conflict_placed_check_is_conversation_scoped`, `test_kept_conflict_survives_own_session_switch`, `test_kept_conflict_exit_warning_names_the_stamp_conflict`, `test_kept_conflict_on_the_stamps_off_route_stores_the_absent_suffix`, `test_kept_conflict_exit_count_matches_each_stored_row_once`, `test_kept_conflict_exit_count_takes_untimed_view_rows_as_stored` and `test_kept_conflict_exit_count_reads_the_session_once`; `test_multi_conflict_view_is_not_kept` and `test_busy_cold_tail_exit_keeps_the_lock_reason_and_whole_count` are guards; the cold-tail retry's no-op progress and stamps-on keep (#2245's first fix) keep `test_noop_ingest_after_a_resumed_resend_keeps_the_earlier_occurrence`; #2203 `test_resumed_session_that_rewrote_the_cold_view` remains strict-xfail unstamped. #2210 keeps `test_cold_tail_after_home_rebind_is_stored_in_its_own_store`, `test_shared_store_home_rebind_retries_under_the_tail_home`, `test_shared_store_other_home_ingest_does_not_mark_cold_tail` and the detached-tail tests in that file.
- #1880 keeps `tests/test_issue_1880_defer_size_cleanup.py`; #1286 keeps `tests/test_issue_1286_cleanup_rewrite_proof.py`; #2163 keeps the cold-bind tool-group boundary cell, `test_cold_cursor_between_call_and_result_stores_no_silent_copy` in `tests/invariants/test_issue_2163_compacted_cursor.py`, alongside the durable-cursor regressions. These references are coverage mapping, not a claim that those issues are closed.
- The drafts' strict-xfail and RED tests carry over: #742, #756, #769, #783, #784, #924, #1544, #1914, #1935, #1937, and #1133's default-chunk replay cell.
- Each rule added in revision r3.2 has a named case:
  - test_issue_1519 (anchorless and moved-past);
  - #1449 uid reuse;
  - #1967 re-stamped tool pair on a cold resume;
  - #1003(c);
  - [x, x, y] twins;
  - [p, q] → [q, p];
  - [A, B] → [A] → [A, A] → restart → [A, B];
  - unstamped R → R+N1 → R+N1+N2;
  - [A(u)] → [B(u)] → [Z] → [B(u)];
  - a split group at a chunk boundary;
  - a P → L merge with a shared uid;
  - a legacy alt_stamp written after a downgrade;
  - a failed emission write followed by a restart;
  - an all-restamp view.
- Parity guards that are green on v0.29.0 are kept and labelled as guards, not as a child's regression. For example, E2b's two identical unkeyed segments are a guard; #607's fresh-bind twin is the regression.
- test_restart_after_shrunk_resend keeps its pin as an upper bound. The ledger-era target is 0 re-stores.

## 5. Phases (v0.30.0 ceiling 11-18; ships when the gate passes)

Named limits of the saved-output marker compare (#2539), stated here ahead of the phases:
- **Named limit (#2539, counted fallbacks):** the saved-output marker rule holds on the positional and pairwise routes (live child store, off-current end, cold tail). The counted fallbacks compare by content: a missing or rewritten file, or a reused call id, gives one extra copy there, never a loss.
- **Named limit (#2599, a payload file that cannot be written):** at default settings, when the payload file of a recovered saved-output marker cannot be written, the row is stored as the marker the host sent, with no added line, and it stays a marker afterwards, like a result whose saved file was missing at ingest. After the fault clears, a replay with every row stamped that re-sends that call id from the call on stores the call and its result once more, once; one that re-sends from the tool result on stores the result once more, once; for the spillover kind v0.29.2 stores neither, and for the temp-folder kind it stores as many rows or more (the six-replay pins in `tests/test_issue_2599_payload_fault_bare.py`). While the fault persists, replays can store rows again at each replay, as v0.29.2 does (#2605).
- **Named limit (#2544):** if a host replaces a tool result in place with the same position, call id, path, character count and preview but different saved-file content, session-end and delegated-child comparison keep the first-ingested content; the replacement is not stored. On the off-current route v0.29.2 behaves the same. On the delegated-child routes (new in v0.30.0) it is a loss against main before #2539, which stored the replacement among its per-handover duplicates.

The phases:
- **P0, refactor moves: NOT prerequisites (M13).** The cycle break (#2037) and the scheduler-family move land in the refactor window after v0.29.2 if they are ready. P1 and P2 do not wait for them; whichever lands second rebases.
- **P1, ledger and atomic ingest (M15).**
  - Contents:
    - the ledger schema (docs/process/schema-changes.md);
    - one transaction per ingest: the explicit BEGIN IMMEDIATE before the first store read, classification and the complete write list inside it, and the lock-hold counters (§3.2);
    - the compress() single exit, its emission records and its visible failure path (§3.3);
    - the examined-through store mark; leaf and proof mark writers are P2 (§5a);
    - the durable cursor;
    - the lineage key and the provisional merge (§3.8);
    - binding-only migration (§3.6);
    - the P1 tail rule (§3.5);
    - stamp observations;
    - the per-ingest counters (§3.2);
    - the reliability scorer reads relations, so a visible surplus row is told apart from a silent one; P1f writes merge `possible_replay_of` pairs, while per-ingest and tail writes remain deferred to P2 unless the P1 gate needs them (gate definitions below).
  - **Behaviour:** today's classifier keeps deciding. Four fixes take effect at P1, because each one either stores more or skips only on exact evidence:
    1. atomic evidence (class A);
    2. on a cold start, the anchored run at j = 0 on the durable cursor, or on the newest non-refused emission vector read through `emission_candidate`, becomes one more candidate in today's largest-cursor choice (reconcile.py:3107-3141). A withheld emission candidate falls back to today's cursor choice. It never replaces tail matching, so rows stored by a tail retry or an S3 end, which write no vector, are still found (the class B restart family, and a crash between the compress() return and the next ingest);
    3. the single exit write and its visible failure path (#2029's exit half and the #534 residuals; #606 was folded into #1993 as a class F shape fixed by E6, so it closes with P2);
    4. the P1 tail rule (#1440 item 1), including D-n's identity-conditioned no-op progress and single-conflict keep on cold-start and stamps-off S3 retries (#1838, #2205, part of #2206; §3.5), with its named P1 known limit.
  - It closes the [P1] children in §4.
  - **Gate for P1:**
    - Excluding the named **undo-and-resend after a busy session end** limit (§3.5), the injected-crash cells (the gate cells defined below: C1-C4, the failed-savepoint cells and the session-end tail, including one frozen before any decision and retried after other ingests) show 0 loss and 0 silent surplus. A surplus row is visible only as defined below; any other surplus row fails.
    - The release spec's existing turn-latency bars hold (D5 and D7). D2 measures facts kept, not latency.
    - Write-lock hold is at most 50 ms at p90 and 250 ms at p99 on per-turn ingests over a stored view of 2,000 rows, read from the new counters. On a view of 2,000 new rows, the hold is reported against v0.29.2's on the same view and host, and fails only above a 2.25 times regression tripwire (r3.7).
    - Busy errors stay within the allowance defined below against v0.29.2, on the same cells (r3.6). This is the P1 lock gate (r3.7).
  - **Gate definitions (r3.5, for P1h; the lock and busy bars r3.6; the busy bar as the lock gate r3.7):**
    - The gate cells are:
      - C1-C3, a fault at each former commit point. In `test_fault_at_each_former_commit` (tests/test_issue_2055_ingest_transaction.py), C1 (evidence before the INSERT) is the boundaries b, c, d, e and f, C2 (evidence after it) is h, i, j and k, and the INSERT boundary is the row write itself. C3 (the writes that come with the cursor advance, `_persist_ingest_replay_evidence` and `_rekey_durable_commit_proof`) has no boundary in that test yet; P1h adds one.
      - C4, an emission-write failure followed by a restart.
      - Failed savepoints: the ingest-vector write (its savepoint also holds the bindings and stamp observations) followed by a restart, because the durable-cursor candidate depends on that write; the adoption or merge savepoint; and the tail-binding savepoint, each followed by later ingests.
      - The session-end tail cells listed above.
    - C1-C3 and the INSERT boundary also run with process death (`os._exit`), not only with in-process exceptions. The only accepted untested fault is a failed `generated_unproven` relation write (§3.3). A generated row stored by a tail retry is judged like any other row.
    - Surplus is checked across the whole store, not only in the cell's session. A surplus row is visible when it carries a `supersedes` or `generated_unproven` relation, is linked by a `possible_replay_of` pair to the row it duplicates, in either direction (E4; the P1f merge pairs are not ordered by store id), or carries a complete `composite_of` decomposition (next bullet). Any other surplus row fails, including one that carries only `composite` or `split`: those relations sit on a stored part and only group the parts, so they explain no extra copy.
      - **`composite_of` (written 2026-11-08, before r9; r8 failed on its absence and keeps that verdict).** A stored user row C is visible through `composite_of` when its segments, in ordinal order 0 to n-1 with n of at least 2, are each an earlier stored user row of C's session, or the host's leading todo scaffold at ordinal 0 only; when C begins with the host's todo injection header (in the scaffold, or in a stored todo row at ordinal 0); and when the segments, joined by a blank line, reproduce C's text byte for byte. Each stored part row counts for at most one composite, the one with the lowest store id, so a later composite that repeats an already-counted part is not visible through `composite_of`: a replayed composite needs its own `possible_replay_of` link. `composite_of` never changes a store or skip decision; it marks a copy the product stores anyway. The gate receipt reports the composite-credited rows by store id and count. They are not in M3's numerator, because a verified composite is not doubt, as with `supersedes`.
    - P1h PR5 writes consume-once `possible_replay_of` links for cursor-0 "persisted ambiguous delta" batches to the oldest unused same-session rows with equal stored role and tool fields, trying exact content before nonempty content stripped by the product's reasoning-block remover and vetoing different known host stamps, while recording content-free ingest routes without changing stored message rows.
    - **Borrowed-stamp links (#2055, PR #2421).** When the host shows a user prompt on the stamp of the prompt that was in flight at a compaction, the later of the two stored copies carries one non-consuming `possible_replay_of` link to the earlier one (its borrowed stamp in the relation's `observed_at`; every other linker's reservation counts only links with `observed_at` NULL, and the borrowed linker links only a target that has no incoming link of any kind). Known limit, attribution only (#2443): earlier copies are found through the ledger's identity bindings, so a copy stored while the ledger was off is invisible, and the later copy can link to another, bound copy where complete bindings would have given two candidates and no link. No row is lost or changed, and per-key counts are unchanged.
    - **Undo-retained rows (r3.9).** When the host undoes a turn, it keeps the undone rows in its own database as inactive (`active = 0`, not compacted), and LCM-X keeps the copies it stored before the undo. A stored row is undo-retained when the host holds an undone row with the same content key in the same session, and the stored row's host stamp (`observed_at`) equals that host row's timestamp, which proves it is the same occurrence. An inactive host row does not count when the host also displays a row with the same session, key and timestamp: an in-place compaction leaves the original that way beside its displayed clone, and that row was never undone. Each undone host row accounts for at most one stored copy. An undo-retained row is neither expected nor surplus, and it is not in M3's numerator (a kept row is not a duplicate). It is reported in its own count with store ids, next to the host's rewind count. A copy with no stamp, or with a different stamp, is not undo-retained and is scored as surplus as usual.
    - The absolute lock bar is read from the per-ingest counters on the 2,000-row synthetic ingest harness (tests/test_issue_2055_cold_cursor_cost.py), in two per-turn shapes, each judged on its own: the stored-view replay it runs today, and a growing view, which P1h adds: the first timed call's view is the stored 2,000-row view plus two rows not yet stored, and each later call's view is the previous call's view plus two more, so every timed call inserts two rows. P1h marks the harness `latency` and asserts the absolute bar behind an opt-in environment switch; ordinary runs skip it and report the measured values. The gate cells record their per-ingest holds beside it.
    - The harness also measures a 2,000-row view of new rows, so that the INSERT and the writes after it fall inside the measured hold, but it does not assert the absolute bar there. v0.29.2 itself holds the write lock for about 165 ms on that view, so r3.5's absolute bar could not be met on it by any design that inserts the rows in one transaction (r3.6). That shape has a relative measure instead, against v0.29.2's GA tree (the rc1 tree, 7594beb7). Since r3.7 its ratios are reported and must not exceed a 2.25 regression tripwire; r3.6's 1.25 bar no longer applies:
      - One run is a fresh process and a fresh store per tree, ingesting six 2,000-row views of new rows into one session, at each tree's shipped defaults with background maintenance, embeddings, extraction and network access off in both. A call's hold is the longest continuous period, between the call's start and end, in which the monitor sees the database's write lock held; two periods less than one poll interval apart count as one. Both trees run in WAL mode, so one lock definition applies to both.
      - The bar compares, per tree, the median hold over all calls of ten runs per tree, interleaved, on the same host. The report gives the candidate's ratio to v0.29.2's. It also compares each call position on its own (the first to the sixth call of a run), as the median over the ten runs, so a slow call that recurs at one position in every run (the first call of a fresh process, say) cannot hide under the median of all calls; every position's ratio is reported as well. So is the ratio of the median, over the ten runs, of each run's longest hold, so a slow call that recurs in every run at varying positions cannot hide either. The tripwire fails the gate when any of these ratios (all calls, any position, run-longest) is above 2.25.
      - Why r3.6's 1.25 ratio bar became a 2.25 tripwire (r3.7). The ratio is a proxy. What a user feels from a longer hold is another writer failing on it, and the busy bar below measures signalled SQLite busy and locked failures on the judged calls, under its contention schedule, at the product's own busy budgets. Latency from waits that succeed is a coverage gap (r3.9): no bar runs the busy bar's two-writer schedule. D5 and D7 time turns without that contention, and D7 times compress() after the explicit ingest. The busy-bar run therefore reports the wall time of judged calls that succeed after waiting, as a reported number, not a gate. r3.6 gated the ratio at 1.25, which the candidate cannot meet without M5's classify-before-BEGIN split: the lock monitor puts main's hold at about 1.9 times v0.29.2's on this shape (local, three runs per tree, a shared host), and #2293's first step removes only part of that. M5 splits classification from the write that depends on it, which makes it the riskiest change left in the release; the release defers that risk unless the busy bar fails, and keeps the hold tripwire, the absolute lock bar and the latency bars. So M5 is shelved unless the busy bar fails (M5). The 2.25 tripwire is a fixed policy threshold about a fifth above that preliminary ratio, meant to catch a hold that gets clearly worse than main's rather than noise; it is not proof that ten runs separate a small rise from noise, and it is not an allowance to grow into. The ratios come from the lock monitor below; a failure is met by changing the candidate, not the tripwire.
      - The lock monitor that P1h adds to the busy-bar instrument (bench/instruments/busy_bar/holds.py) measures it. Each tree is loaded by path. A separate process polls the database's WAL write lock without acquiring it (it tests the lock with `fcntl`), so the measurement adds no work and no waits inside either tree. Both processes stamp times with the same system-wide monotonic clock, never wall-clock time; the engine process records only when each call starts and ends. The instrument's README fixes the poll interval, which bounds the error at each edge of a hold.
    - The lock bars' gate values come from one gate session on a declared quiet host. For the relative measure and its tripwire, that session is the ten interleaved runs per tree.
    - The busy bar compares v0.29.2 (its GA tree is the rc1 tree, 7594beb7, plus release notes) with the candidate. It runs host-level versions of the gate cells: the same operation sequences, driven through the public engine API while a second LCM engine writes to the same store on a fixed contention schedule, loading each tree by path. The schedule gives both trees equal exposure: a fixed number of second-engine writes per gate-cell operation, each a 2,000-row view of new rows, with the gate-cell operation starting at a seeded random offset that is the same in both trees, so neither tree's lock timing is favoured (r3.6). It runs at the product's own busy budgets. Store connections wait 30 s, so the ingest and restart cells rarely see busy failures. The bar bites where a write waits less: the session end waits 50 ms; the candidate's compression exit write and the compaction telemetry write wait 100 ms; a few single-row writes do not wait at all. An operation that raises is recorded, and the cell continues. It counts as busy when SQLite reported busy or locked, by error code (extended codes included) on the raised error or its cause; any other raise makes the run inconclusive. Per cell, over twenty runs per tree, the bar fails when the candidate's busy failures exceed 1.25 times v0.29.2's, rounded up, plus one. The 1.25 is the policy allowance for the work the exactly-once ingest adds inside the transaction, such as the ledger writes (r3.6), and the one absorbs timing noise. At small counts the one would let a repeatable rise pass (1 against 3 in twenty runs), so when v0.29.2's count in a cell is below 8 and the candidate's is higher, both trees run sixty more runs of that cell, continuing the seeded offset sequence, and the rule applies to the eighty-run totals. A failure is met by changing the candidate, not the allowance; it is also what makes M5's fallback due (r3.7). A second set of twenty runs per tree, with every store connection's busy timeout lowered to 100 ms, is a positive control. Its counts are reported and decide only whether the bar is conclusive: in each tree, each operation class the bar judges (ingest, compression and session end) must show at least one busy failure, because a failure in one class does not show that the schedule reaches the others' writes. A class with none leaves the bar inconclusive, and the schedule's constants change in the instrument's README before the gate run. One inconclusive run makes the bar inconclusive; runs are not replaced. The instrument's README fixes the schedule's constants (second-engine writes per operation, the offset range and seed, which connections the control lowers), and the gate run uses them unchanged. It counts busy failures per operation, for both engines: an ingest, compression or session end counts once if at least one busy line is logged while it runs, however many lines it logs. A signal belongs to the engine that emitted it and to that engine's judged call (the public API invocation) running at the time: a signal from the other engine never counts for it, and internal writes, the compaction telemetry write included, belong to the class of the call that made them. Lines are matched by substring in both trees, so every variant counts: `sqlite_util`'s write-lock recovery warning, `LCM ingest failed` lines whose error is SQLite busy or locked, and `skipped due to SQLite lock`. A failure the engine catches counts too: the instrument captures the LCM loggers at DEBUG in both trees, and any record that an engine logs during one of its judged calls whose attached exception, or its cause, is SQLite busy or locked by error code counts for that call, such as the compaction telemetry write's `LCM successful compaction telemetry update failed`. In the candidate, an operation also counts when the engine's busy counters rise while it runs: `ledger.emission_busy` for the compression exit write, whose warning is logged only once per engine, and `ledger.tail.busy_at_end` for a session end, which repeats its log line. An operation counts once whichever signals fire; v0.29.2 has neither counter, so nothing is added there.
    - Per-ingest and tail `possible_replay_of` writes stay P2 work, unless a gate cell shows a surplus row that is not visible as defined above. In that case P1h adds them before the gate can pass.
- **G, admission** (in parallel with P1; a gate prerequisite). #1931 and its delegated-child reliability cell. #2042's children went to #1931; its top-level part moved to v0.30.x on 11-08 (a named loss limit in §5), so it is not a v0.30.0 prerequisite. Own spec, own PR. #2482 (from the r7 driven run) stores an interrupted child's rows at each model call; its reliability cell is `tests/test_issue_2482_interrupted_child.py`.
- **P2, classifier (ships in v0.30.x, after its shadow; r3.8).**
  - Contents: E2b's key order and M14's stamp control, E5a-E5c, the §3.4 evaluation order, PARTIAL with the witness, rank 5 with counts and the budget, migration's classifier, the §3.9 readers, and uid mode `on` (M16).
  - **Shadow first.** Decisions are logged next to today's on every reliability cell (including the uid-capable upstream-main cell and the ACP-driven cells) and on the driven run (defined under the gate below), live. The reference agent's recorded host views, replayed engine-direct, are added when available; the flip never waits on them (r3.8).
  - **Flip bar:**
    - Scope: every reliability cell, whose ground truth comes from the scripted material, and a driven run in shadow that meets every coverage floor of the driven run (defined under the gate below), whose ground truth is the parity audit's exact-content comparison with the host transcript. No calendar soak: the run's coverage, not its duration, is the bar (owner ruling, 2026-11-06).
    - 0 new rows that the shadow decisions would skip.
    - 0 silent surplus.
    - Visible-doubt rows at most 1% of stored rows (M3).
    - Anchorless views at most 0.1% per host.
    - The P1 latency and lock bars hold.
    - The uid default moves to `on` under the same bar, read on the uid-capable cells.
  - It closes the [P2] children in §4.
- **Gate (v0.30.0).**
  - **Scope (r3.8).** v0.30.0 ships P1 and G. P2 ships next, in a v0.30.x train (milestone due 2026-12-02): the classifier and its driven shadow run follow P1 and G rather than delay them, and the dates are ceilings, not targets. v0.30.0's GA follows as soon as its driven audit passes. The P2 shapes this gate would otherwise need are named known limits of v0.30.0, each in the release notes in user terms (who is affected, what happens, the release planned to fix it), and each closes under the v0.30.x gate, which is this gate with none of the r3.8 exemptions plus the P2 flip bar:
    - **Loss limits** (the P2 loss shapes that have a strict-xfail pin). #1525: when the host sends a shortened conversation on its own (for example an undo followed by a compression request that compacts nothing) and then new messages, those messages can be treated as already stored and are not saved; which hosts do this is not established (strict-xfail `test_undo_then_prompt`). A second known route into this class is Hermes' message-sequence repair. It runs before model requests and on session restore, only when message alternation is broken. It merges consecutive assistant or user messages, drops stray tool results, strips unanswered calls, and rewrites the list in place. When LCM-X ingests the repaired, shorter list on its own before the next append, the next new user message is not stored; main 9548dee7 loses it too. No producer run has shown this yet. When the new row arrives in the same ingest, it is stored, as #1525's table shows (lcm-x#1525 issuecomment-6717433582). #2124: after a restart and a compaction, on a host that sends only the new messages, in a session in which one text occurs more than once, the store can carry that text fewer times than the host sent it; the reference agent sends full history (strict-xfail `plain_repeat` and `mixed_repeat`). #2172: after a cold restart, a new tool call and result that repeat an earlier pair compacted out of the view are taken as a replay and not stored; only hosts that reuse tool-call ids (strict-xfail `full-pair`). When a host replaces an unanswered call under the same call id, the identity anchor reads numbers as floats, so a new call whose numerals differ from the stored call's but read as one float (0.1 and 0.10000000000000001, 1e400 and 2e400) is taken as the stored call: its own row is not stored and its result is. v0.29.2 stores neither the new call nor its result (strict xfail `test_the_anchor_reads_different_numerals_as_one_float` in `tests/test_2466_presence_keeps_tool_pairs.py`; one definition of same arguments for both compare sites is planned for v0.30.1). #2247 (§3.5): with ignore patterns configured (none by default), after a busy session end, an undo-and-resend and a no-op ingest, the earlier occurrence is kept and counted at exit, like #1838's undo-and-resend (P1), not stored (P2). The two `ignored_row` cases of `test_noop_ingest_after_a_resumed_resend_keeps_the_earlier_occurrence` now pass as #2247's P1 regression. #2474: only on a home where ignore patterns are or were configured (none by default; LCM writes these placeholders only for ignored rows, and its record of them outlasts a pattern change): after a busy session end, when the session-end view holds one of LCM's own placeholders for an ignored row, an undo-and-resend loses the earlier occurrence without a count. The session end still logs "retry pending"; the later drop is silent. v0.29.x lost it on the same trigger but warned that final messages may be absent. The cold-tail retry cannot rebuild ingest's placeholder decision, which depends on replay state; recording that decision with the tail is the v0.30.x fix (strict-xfail pins in tests/invariants/test_p1e_cold_tails.py). The strict-xfails for #1525, #2124, #2172 and #2474, the 11-07, 11-08, rc1-triage and rc5-triage additions below, and §3.5's case-1 multi-conflict loss below are the only loss exemptions to the rule below. A loss traced to any of them during the audit still fails the gate.
    - **Loss limits added by the 11-07 and 11-08 milestone triage.** Each is fixed in v0.30.x and is a known issue in the v0.30.0 notes. A loss traced to any of them during the audit still fails the gate. A strict-xfail pin is added wherever a reproduction is cheap; a limit without a pin is named here and in the notes.
      - #7: a host merge or replace before the cursor can drop an unstamped new row. In the widest case, when every row is unstamped, a view that replaces all stored rows at the same length is taken as a replay and none of its rows is stored. On Hermes this view comes from /undo of every turn, or from /retry of a one-turn session. Hermes stamps those rows unless the session has no database or the transcript write failed, and with stamps every row is stored. Its pin is the strict xfail `test_short_reply_matching_an_earlier_paragraph_is_stored` in `tests/test_issue_7_anchor_audit_unstamped.py`.
      - #2116 and long-session class A (#2455), what remains: a moved tool-call row or result below the cursor (class A) is now stored on a turn where the audit also misses a row below the cursor, for the standard tool-call format only (below), when this session, its verified compression ancestors and its recorded rotation predecessors hold at most 10,000 stored rows, 15 million bytes of stored text and 10,000 stored tool-call entries together (all three limits must hold; a Hermes call entry has its own result row, so the entry limit does not bind before the row limit there). The window is sized in SQL, newest row first, from stored UTF-8 bytes (so a NUL inside the text cannot hide the rest) and from each row's tool-call entry count, before any row is loaded. Only the standard tool shape is admitted: every stored row's tool_calls is NULL, or a JSON array of objects whose id and function.arguments are text (checked in the same SQL pass). Any other stored row in the scope gives main's result for the whole audit and logs one INFO line, so a store holding non-standard tool shapes (an array stored as a string, NaN, object, null or absent arguments, a non-object entry) keeps main's result under #2467 (`tests/test_2466_presence_tool_shape.py`). The window is sized this way because the audit runs under the write lock: at each limit its added wait stays within 150 ms, measured at a load of at most half the cores (`tests/test_2466_presence_wait_bar.py`: PR CI checks each shape's result, and the nightly latency cell checks the bound times `LCM_PRESENCE_TIMING_SLACK`, default 4). Only call and result rows are checked, by their stored text, so the audit loads no payload file. Past any limit the check gives main's result and logs one INFO line: a session whose history, counting its compression chain and recorded predecessors, is larger than the window (10,000 rows, 15 MB of stored text or 10,000 tool-call entries) gets main's result for class A, a named v0.30.x loss limit under #2467. Every trip (a limit, a non-standard stored tool shape, a failed read) keeps main's plan exactly: every row from the first missed row to the cursor, except the missed rows, is a positional replay, with main's INFO line (`tests/test_2466_presence_trip_keeps_mains_plan.py`) (`test_2455_past_presence_window_moved_call_is_stored_named_limit`, strict xfail). Tool rows follow one rule: one id is one invocation. A call or result id stored anywhere in the scope counts as stored. A new call is stored only with every result of its ids in the view (stored now, already stored below the cursor, or at or past the cursor, not a replay and not dropped by the ignore patterns); a new result only with its call stored, or stored now. Reused ids compare call rows by their ids, tool names and arguments: string arguments as stored first, then, only for an id whose stored and shown forms differ or whose arguments are not a string, parsed as JSON within a 256,000-byte budget per audit (past it the id stays reused, main's result); result text is not compared, since the store can hold an externalized or host-pruned form of the same result. A tool segment that holds a stored row at or past the cursor is left as main leaves it, since a segment is replayed whole or not at all. An id whose call rows differ between the view and the window, or that the view shows on more than one call row or result, is reused (#2172): its rows keep main's result. These stay as on main (#2467): those reused ids; a call whose arguments ingest externalizes (an inline data URI with 256 or more base64 characters, a run of 4,096 or more base64-alphabet characters, or a line-wrapped base64 block), so its stored and shown forms differ and the id reads as reused (`test_dangling_call_with_a_base64_argument_then_its_result_below_the_cursor`, strict xfail); a moved tool row on a turn where the audit misses no row, since the presence check runs only when it does (`tests/test_2466_presence_round5_gate.py`, strict xfails); and a segment straddling the cursor whose unstamped results were stored (`test_e2_unique_ids_straddling_segment_with_a_lost_result[results-unstamped-*]`, strict xfail). A replaced reply (#2116) is no longer covered by this change: a text row's identity can load payload files the window cannot bound, so text rows keep main's result and #2116 is planned for v0.30.x under #2467. What is true now: an UNSTAMPED reply the host replaced below the cursor is not stored while the session runs; a restart stores it, together with copies of the rest of the unstamped history (#2479, #1674's class). A stamped reply, which Hermes sends unless a session has no database or a transcript write failed, is stored while the session runs (`test_a_stamped_replaced_reply_is_stored_warm`). The unstamped case is pinned by `test_2116_a_replaced_reply_past_the_audited_tail_is_stored_warm`, `tests/test_2116_text_presence.py` and #1286's warm-path tests, strict xfails; adding it back waits for #2479. If any of those reads fails, ancestry cannot be verified with state.db present, or a rotation predecessor write failed in this process, only the audit's own finds are stored and a warning is logged. Under #2463, a residual remains where the ancestry looks complete but is not: there is no state.db, or a readable state.db lacks the child or parent row (the chain then reads as complete), and a predecessor record was never written in an earlier process (including a write that failed there). In that case the missing ancestry can still cause carried rows to be stored again. A predecessor write that fails in this process ends the scope for every session in it, in every engine of the process, so that case falls back to main's result. A reply whose text carries the CONTEXT SUMMARY markers is still taken as LCM scaffold and is not stored warm, and a redacted (lossy) row is still kept as a replay, as before.
      - #1428: a uid-only replacement behind an unchanged merged scaffold is lost after the cached prefix consumes the proof.
      - #1519: a new event at a recorded alternate stamp, with identical content, is not stored once the original view is gone.
      - #1563: an in-place edit of an earlier row inside a shorter host view is never stored (also in v0.27.0).
      - #1837: in cold mode, a retried result whose only change is a new uid is dropped.
      - #2377: after a restart, a new tool call and result identical to an earlier stored pair can be taken as a replay and not stored. When the restart follows a stored rewrite of the earlier result, main also stores the earlier call again beside the rewritten result, without a replay link. The fix is planned for v0.30.x (#2414). Its pins are the strict xfails in tests/invariants/test_issue_2377_restart_skip_limit.py.
      - #2110: when no current v4 proof is in force, a user turn shaped like a scaffold can be skipped. That covers a session not yet compacted, a legacy v2 or v3 proof, and a stale v4 proof after a cold rebind retires it. The shapes are a turn that starts with the preserved-objective or task-list prefix, or one that quotes a whole summary part; the task-list prefix is also tracked as #2418, in every proof state. In a session not yet compacted, such a turn is skipped after a restart even at the tail, and while warm when it sits before a stored row. A user turn takes this shape only when it starts with host scaffold text, for example pasted. Its pins are the strict xfails in `tests/test_issue_2110_no_proof_quoted_scaffold.py` and `tests/test_issue_2110_never_compacted.py`.
      - #2422: with many equal user identities, a recorded boundary that becomes ambiguous one view later lets the counted fallback credit an older copy against a new one, so one occurrence is not stored. Main has the same limit one view earlier. Its pin is the strict xfail `test_a_view_that_extends_the_last_one_appends_exactly_the_extension` in `tests/test_issue_2071_delegate_tail_anchor.py`, which landed with the #2071 fix (#2435).
      - #2440: a delegated-child row compacted away after a non-busy pre-compaction store failure is lost (pre-existing; the bypassed compressor writes nothing to LCM and no later view holds the row). Its summary is stored, as the row's only trace (#2435). A busy failure skips the compaction (#2306); a bounded skip or retry for other failures is the v0.30.x fix. Its pin is the strict xfail `test_a_row_compacted_away_after_a_failed_pre_store_is_stored` in `tests/test_issue_2440_failed_prestore_loss.py`.
      - #2482 (residual, fixed in v0.30.x under #2483): a delegated child's rows after its last completed store are lost if the process ends first: while its tools run, or while a store waits more than 5 s on a busy database at shutdown (the shutdown drain then logs one WARNING naming the hashed child id and how many handed-over rows are not yet stored). A child interrupted while its tools run (a kill, or a clean host exit, which ends child threads without a session end) keeps its rows up to its last model call. The host stores that round's tool-call row before the tools run and each result as it finishes, so those rows stay only in the host's database. Every other row of an interrupted child is stored, since the host hands LCM-X the child's list at the start of each turn and before every model call; this covers a child that bound its own engine in this process as a delegate (every delegated child on the pinned hosts), including after its own compaction moves it to a new session id. The rows are written only through that engine and only while it still serves the profile it served when the child started; otherwise the child keeps main's end-of-turn path and one WARNING says so, so no row lands in another profile. A store that finds the database busy (the store lock or the engine) is retried a few times by its worker and is otherwise left to the next hook; if the database stays busy until the process ends, those rows are lost (the busy-database shape of this limit; at a clean shutdown it is the 5 s drain and its WARNING). A child that never bound an engine, or one whose host has no `subagent_start` hook, is stored only at its end, as before. Its pins are the strict xfails `test_residual_a_child_interrupted_while_its_tools_run_keeps_that_round` and `test_residual_a_store_stuck_past_the_shutdown_drain_loses_the_queued_list` in `tests/test_issue_2482_interrupted_child.py`. Recovery from the host's database at the parent's bind and at exit, after a form probe, is the v0.30.x fix; the driven-run bars are unchanged, so a gate run that hits this shape fails.
      - #2419: a warm ingest of a view that starts with a tool call and does not extend the cached view stores nothing (for example `[U, A, X]` followed by the whole view `[B, Y]`). No host path is known to produce this view. It has no pin yet; its strict-xfail pin lands with #2414.
      - #2452: the identity-anchor prefix audit never examines tool rows. A tool call and result replaced before the cursor are lost; a pair inserted before the cursor stores its result without the call. #2466's presence check stores such tool rows only on a turn where the audit also misses a row, for the standard tool-call format and inside its window (the #2116 and #2455 line above); on every other turn, and on any trip, this limit holds. Its pins are the strict xfails in `tests/test_2466_presence_round5_gate.py` (a moved tool row on a turn where the audit misses no row).
    - **Loss limits added by the rc1 triage (11-08).** Each is fixed in v0.30.x and is a known issue in the v0.30.0 notes. None licenses a new loss class against main, and a loss traced to any of them in the driven run (r8) still fails the gate.
      - #2259: after a cold start, a fresh occurrence of a tool step whose rows are byte-identical to stored ones (the same tool-call id and result), and a byte-identical user row after it, are taken as a replay, and none of the three is stored, even when new host stamps or uids show they are new. It needs a history rewound on the host and the same call made again; no host route has been shown. It is the deliberate byte-identical residual of the legacy reconcile, so main has it too. The P2 classifier's stamp and uid vetoes are the fix, with #2377 and #2414. Its pin is the strict xfail `test_fresh_byte_identical_tool_step_after_a_cold_start_is_stored` in `tests/invariants/test_issue_2259_cold_byte_identical_step.py` (it asserts the call, the result and the user row are all stored); the replay control in the same file passes.
      - #2197 (checked with #2259): on main its redirect does not occur for a host view that holds every stored pair; the owner-keyed pair counter blocks it. A loss on these inputs needs a stored copy that the view leaves out, which is #2259's class above. Its duplicate shape is listed under the surplus limits below.
      - #2191: after a cold bind through a durable compaction proof, when the host re-stamps only one half of a stored tool pair (only the call, or only the result) as a new occurrence, that half is stored and its partner's copy for that occurrence is not. Its pin is the strict xfail `test_a_half_new_pair_is_stored_whole` in `tests/invariants/test_issue_2191_half_new_pair.py`.
      - #2253: a busy session-end tail still pending when the gateway stops is missing from the store until the host resumes that session. It is never stored after /new, and no exit report is logged; the warning logged when the end is queued (`unflushed=N`, naming the session, §3.5) is its only signal. The fix is upstream (the host calling the engine's `shutdown()` at teardown), so the limit holds until that fix reaches the host. Today's behaviour is pinned as a passing test, `test_busy_end_tail_at_hard_exit[gateway_today]` in `tests/invariants/test_2253_gateway_exit.py` (the tail is missing and no exit report is logged); an LCM-X strict xfail could not turn green from an LCM-X change. Revisit trigger: when the upstream teardown fix reaches a supported host, a fixed-host case that asserts nothing is lost is added, and this line is retired.
      - #2042: a top-level session whose host source is Desktop can end with no LCM-X rows. The cause is unknown; its diagnostic logging (#2332) is on main. The driven run's sources so far were acp and tui only, so it cannot exercise this; if r8 records a Desktop-source session, r8's audit decides instead. The D5 reference-agent window records Desktop-source sessions' row counts, judged under D5's own rules. It has no pin. The top-level fix has its own spec and PR in v0.30.x.
    - **Loss limits added by the rc5 triage (11-10).** Each is a known issue in the v0.30.0 notes and is planned for v0.30.1 unless its line names another release. A loss traced to any of them during the audit still fails the gate.
      - #2543: when a non-current session ends (another session is active), LCM-X compares the rows the host sends with the stored rows and skips the rest of that batch if an earlier row does not match. The same skip happens when the store is busy at the end (a busy read, or an append that fails as locked) and the tail is retried later. A row holding an inline encoded block (line-wrapped base64, or a data URI) in a tool call's arguments or in list-form content can fail that compare even when the host re-sends it unchanged, because the stored side carries LCM-X's own escaping; the rows after it in the batch, usually the final reply, are then not stored. v0.29.2 skips the same batch and in addition can lose the final reply when the store is busy at the end, with no inline block. Pinned by the strict xfails in `tests/invariants/test_issue_2543_cold_inline_block.py` (the busy read on the matrix's cold-pairwise and cold-counted routes, with both encoded shapes inside a tool call's arguments); a plain call on the same routes stores the reply.
      - #2583: a turn whose tool-call arguments are JSON nested about twice the interpreter's recursion limit deep (about 2,000 levels at the default limit) stores no rows: on a delegated child the whole handover, on the main session that turn, and every later turn or handover that still holds the row. This needs Python 3.12 or later; on 3.11 the JSON parser stops at the recursion limit, the arguments stay unparsed text, and the turn is stored. The main-session case also occurs in v0.29.2; v0.29.2 does not store helper-agent sessions. Its pin is the strict xfail `test_a_deeply_nested_argument_turn_is_stored` in `tests/test_issue_2583_deep_nesting_pin.py` (main-session ingest).
      - #2547: with payload externalization turned off (`large_output_externalization_enabled = false`, not the default), a host saved-output marker is stored inline with LCM-X's identity and generation lines added, and that stored row never matches the marker the host sends again. An off-current end, or a busy end's retried tail, then skips the rest of the batch as in #2543, and the rows after the marker, usually the final reply, are not stored. The #2539 fix covers only the default, where the stored row is externalized and carries the marker fields the compare uses. v0.29.2 loses the same rows with this setting (control of 11-10: the final reply is dropped in 4 of 4 cells on both trees). On a delegated child's live hook the same mismatch stores the saved result again on each model call, unmarked. Planned for v0.30.1. Pinned by the strict xfails `spillover-noext` and `tempdir-noext` of `test_offcurrent_end_stores_final_reply` and `test_offcurrent_busy_cold_tail_retry_stores_final_reply` in `tests/invariants/test_issue_2539_offcurrent_marker_end.py`.
      - #2599 (fixed in v0.30.0, at ingest; found in the rc5 triage): at default settings, when the payload of a recovered host saved-output marker cannot be written (the payload folder cannot be created, or the payload file write fails), v0.30.0-rc5 kept the marker inline with LCM-X's file-generation line added. That stored row never matched the marker the host sends again: an off-current end, or a busy end's retried tail, skipped the rest of the batch and the rows after the marker, usually the final reply, were not stored, and a delegated child stored the saved result again on each model call. v0.29.2 stores the marker bare there and keeps the rows. The fix stores the marker as the host sent it in that case (the generation line is written only with externalization off). Cells: `tests/test_issue_2599_payload_fault_bare.py` (both marker locations, a payload write fault and a payload folder fault: off-current end, busy retried tail, delegated child, and the controls at externalization off and with no fault).
      - #2603 (fixed in v0.30.0, at ingest; found in the rc5 triage): with sensitive-pattern redaction on, a saved file from Hermes's spillover folder whose preview part redaction changes was externalized as its redacted text, which no longer starts with the host's preview, so the session-end rule never matched the host's marker: an off-current end lost the rows after it, usually the final reply. v0.29.2 stores the marker for this folder and keeps them. The fix stores the marker as the host sent it in that case (redacted like any stored text). For these rows LCM-X keeps the marker, not the saved file's full text: rc1 to rc5 kept that text and could lose the final reply; v0.29.2 never kept it (#2604 tracks bringing the recovery back with the typed compare). What else gets worse than rc5: a cold replay of such a row without stamps on its assistant and tool rows stores the replay again, as v0.29.2 does (#2604, which also tracks the temp-folder kind, unchanged here and lost by both versions). A store a release candidate wrote (v0.30.0-rc1 to rc5) can hold such a row as its externalized text; when the same call id then returns with the identical marker, a delegated child stores the result one extra time and compaction of that session publishes nothing, while no row is lost (accepted for v0.30.0; #2604, the typed compare planned for v0.30.1). Stores no candidate wrote compact as v0.29.2 does. Cells: `tests/test_f3_spillover_redacted_preview.py`.
    - **Named limit, not a loss (deferred to v0.30.x).** #2070: a delegated child of a session excluded by `LCM_IGNORE_SESSION_PATTERNS` (or the stateless patterns) that rotated by compression is refused only on the shared route; on the clone and prototype routes it is stored. That is a config-honour gap, never a lost row. The v0.30.0 attempt (#2420) read the parent's live binding, and three review rounds each found a new stale-binding path that refused a normal parent's child, so the refusal is deferred. Its pin is the strict xfail `test_the_excluded_live_parent_refuses_its_child` in `tests/test_issue_2070_live_parent_exclusion.py`; the other tests there are guards that a normal parent's child is stored.
    - **Named limits, surplus not a loss (fixed in v0.30.x).** These store a row twice; none drops one. No relation marks the extra rows, so they are not loss exemptions: the gate audit counts them as silent surplus and fails the gate if it hits them.
      - #2552 (rollback to v0.29.2): a tool result Hermes saved to a file, which v0.30.0 stores in full, is stored again with its tool call at the first v0.29.2 replay after a rollback. The copy carries no relation and does not grow on later replays; nothing is lost. It is v0.29.2 code, so no v0.30.0 pin can hold it.
      - #2558 (v0.30.0 shipped the first-replay copy as a named duplicate; #2584 fixes it for v0.30.1). What remains, upgrade replay with a repeated marker: the store holds a tool result as a bare saved-output marker (written by v0.29.2, or by v0.30.0 when the file was absent at ingest). The host then reuses that tool-call id with the identical marker, either in part of the history (a full history whose earlier user turns were re-stamped counts as part) or, for a data-URI preview of a file in Hermes's spillover folder, in the full history (the full-history case reopened in v0.30.1 when #2661 removed #2584's ordered-prefix binding, which had lost rows that v0.30.0 keeps). On this shape a later replay stores the repeat once more (the second replay in the pinned cells). Nothing is lost, in the pinned cells a third replay adds nothing, and at no step does the store hold more rows than v0.30.0, which already stores that copy at the first replay (full-history spillover data-URI cells: v0.30.0 `[4, 10, 10, 10, 12]`, v0.30.1 `[4, 8, 10, 10, 12]`; full-history temp-folder cells: v0.30.1 `[4, 8, 8, 8, 10]`, and v0.30.0 the same except `[4, 10, 10, 10, 12]` for the CRLF file). No supported host is known to repeat an identical marker under a reused call id. A stored bare marker matches a host row only when the two are byte-identical after placeholder restore and redaction on both sides; nothing is recovered from the saved file. Its pins are the strict `NamedLimit` xfails on nine reconcile-replay cells in `tests/invariants/test_issue_2539_compare_matrix.py` (the seven `occurrences-2/shifted` cells and the two full-window `v0292/data-uri/spillover/{identical,present}/occurrences-2` cells), the counts in `test_shifted_repeated_call_upgrade_replay`, and the L2 counts `[4, 7, 9, 9]` of `test_repeated_call_upgrade_replay_consumes_each_row_once`, both in `tests/invariants/test_issue_2558_legacy_marker_identity.py`.
      - #2559 (open at default settings; fix planned for v0.30.1 on #2572): a delegated child's tool call whose arguments hold an inline encoded payload, or a list-content row whose part holds one, is stored once more when the host re-sends it unchanged: one extra copy on the live hook and at the child's end, up to two on the counted route, up to three after the helper agent's compaction, and none after the second handover. Nothing is lost. Pinned by the strict xfail `test_an_identical_inline_payload_call_is_stored_once_across_handovers` in `tests/test_issue_2559_second_copy_pin.py`.
      - #2440 (residual): after a failed pre-compaction store, the compacted head is stored once more. Outputs are exempt only over an input this pass stored.
      - #503: after two recovery fits of a repeated user turn and a restart, the projected user row is stored once more. Its pin is the strict xfail `test_repeated_recovery_preserves_user_source[repeated-fit]` in `tests/invariants/test_identity_seeds.py`, which raises `ReprojectedUserStored` only on that exact shape.
      - #2439: after a delegated child's stored-tail anchor is rejected, a later restart can store the kept rows again. The rejection stores the rewritten head after the kept rows, so the stored tail ends on a row in front of the anchor, and only the in-memory boundary protects the next turn. It needs one restart after a warm rejection, or a second restart after a cold one, with an identical rewritten view and no new row. Main loses the rewritten head on the same shape. Restart resume of a delegated child is not reachable on today's host (#2071). Its pin is the strict xfail in `tests/test_issue_2439_second_restart_restore.py`; a durable boundary is the v0.30.x fix.
      - #2461: when the host points an existing session at a new routing key (for example a CLI handoff, or a /resume from another room), the session's next warm turn stores its whole history again under the new conversation id. The copies carry no relation. In the D5 clone-run preflight one such turn stored 1,384 rows against 8 new host rows. The finding comes from that run and a code reading; it is not yet reproduced on main and has no pin. A D5 runner change that re-keys the copied rows too, so the clone run measures the upgrade instead, is under review (#2460); until it lands, the clone run can include this re-store. Keeping a session's rows bound across a key change is the v0.30.x fix.
      - #2463: after a compression hands a session to its child, when LCM-X cannot verify that chain (no state.db, no row for the child, a parent that did not end by compression, or a fork marker) and the host then inserts a row before the cursor, the next ingest stores the parent's last prompt and reply again under the child, with their original stamps. The copies carry no relation. Engine-direct on main, that ingest adds 5 rows where 3 are new; with a verified chain it adds the 3. It has no pin yet. Letting the child see its recorded predecessors' rows is the fix.
      - #2468: when a tool call's row was not stored at its turn, a later ingest that brings that call (typically after a restart or a rebind, when the host sends its full history) stores the call once and stores its tool result a second time, with no relation. The call can go unstored past the class A presence window (#2467) or after a failed presence read. This is never a loss; its pin is `test_2468_a_late_call_does_not_store_an_unlinked_second_result` in `tests/test_r6_form_b_and_2468.py` (strict xfail). The fix links the second copy to the stored result (`possible_replay_of`), in v0.30.x. A row of this shape in the gate audit is unattributed silent surplus and fails the gate (a named surplus limit is not an exemption); the fix then moves into v0.30.0.
      - #2374: after an evidence fault that persists past its retry (or a busy error followed by a one-off evidence fault, which gets no evidence retry), the ordered-prefix fail-open path can store the already-stored last row a second time, shifted by a stamped insert before it. Nothing is lost (the persistent-fault regression in `tests/invariants/test_issue_1815_faulted_ingest_shapes.py`). It has no pin yet.
      - #2118: after a held survival-fit pass re-forms the summary carrier around the first kept user row, and the host commits that list in place, a restart before LCM-X's next ingest of the session stores the re-formed carrier (LCM-X's summary text followed by that user row's text) once more, as a new plain user row with no marker (unstamped, or at the host's stamp). The user row's own copy stays single, and nothing is lost. When an ingest runs before the restart, nothing extra is stored. Its pin is the strict xfail `test_a_committed_refit_carrier_is_not_stored_after_a_restart` in `tests/invariants/test_issue_2118_refit_carrier_restart.py`, with the passing guard `test_a_refit_carrier_claimed_before_the_restart_is_not_stored`.
      - #2488 (the "625" residual of #2378): after a session end and resume, a todo snapshot that the host merges with the next prompt into one user row is stored as a new row, with no composite relation to the stored todo and prompt rows. Its pin is the strict xfail `test_625_todo_prompt_composite_with_stamp_transfer_copy_is_replay` in `tests/invariants/test_issue_2378_stamp_transfer.py`.
      - #2134: a hidden-only or overflow-recovery pass, then a host commit, then a restart before the next compaction, can store a copy with no relation. It was not reproduced engine-direct and has no pin yet, so nothing here covers it: it needs a pass whose output keeps its input's replay identities in different bytes, and the probes on main (a reasoning strip, a redacted secret, a quarantined repeated reply) produced none. Such a copy in the driven run is silent surplus and fails the gate. Its restart pins, reliability cell and predicate change are the v0.30.x fix.
      - #2197 (duplicate shape): a session stores a tool call and result, 70 more rows, then the same call and result again (a reused tool-call id). After a cold restart with the cold-bind cursor at 2, the host's view repeats both pairs and adds a new turn; the first pair's prefix copy sits outside the 64-row stored tail, so the whole-prefix reservation leaves nothing to prove the second pair, and that already-stored pair is stored again with no `possible_replay_of` link. Nothing is lost. The pin forces the cursor, as the issue's own probe did; no natural cursor source has been shown to produce it. Its pin is the strict xfail `test_a_replayed_group_after_an_out_of_tail_prefix_copy_is_not_a_silent_copy` in `tests/invariants/test_issue_2197_prefix_reservation_duplicate.py`, with a passing in-tail control.
      - #2490: in a session rotated by compression, when the predecessor lookup (`_rotation_restamp_metadata`: the read of the predecessor's snapshot, or the stored-row query by stamp that follows it) raises during the ingest that carries a re-stamped user turn, that turn's second copy in the child session is stored with no `possible_replay_of` link: the fallback (#1523's durable recovery) links only rows of the current session. The ingest records no failure. Its pin is the strict xfail `test_rotation_metadata_failure_still_links_the_carried_copy` in `tests/invariants/test_issue_2378_restamp_link.py`; `test_rotation_metadata_failure_degrades_to_durable_recovery` beside it keeps the passing invariants (the recovery runs, nothing is lost, no ingest failure).
      - #2431 (item 4): after a published compaction, a retained user prompt (the model-switch note plus the prompt) is stored at its stamp; after a warm or cold rebind the host shows that prompt at the same stamp with one leading space and re-stamps the carried turn. Main stores the leading-space prompt again as a new row, and the carried turn's second copy with no link: two silent copies. Its pin is the strict xfail `test_a_leading_space_retained_prompt_is_not_a_silent_copy` in `tests/invariants/test_issue_2431_leading_space_retained_prompt.py`, with a passing control.
      - #2436: on a legacy store whose rows have a blank conversation id (NULL or empty), after a cold restart the host sends a view with a new first row that repeats a stored tool call and result. Main persists that batch at cursor 0 and stores the call and result again with no `possible_replay_of` link. Its pin is the strict xfail `test_a_cursor0_tool_pair_over_a_blank_conversation_id_is_linked` in `tests/invariants/test_issue_2436_blank_conversation_tool_pair.py`; the padded-id control passes. Its fix must agree with the blank-id rule that `tests/test_issue_2305_cursor0_replay_links.py` pins for assistant replies.
      - #2491: a list is rotated into a compression child whose chain verifies, and the child stores its own turn with an unstamped reply; the host then inserts an unstamped row before the carried parent tail. The next warm ingest stores the child's reply a second time with no relation. Nothing is lost. (Without the host's session database the same ingest also copies the parent's carried prompts, which is #2463.) Its pin is the strict xfail `test_a_steer_before_the_carried_tail_does_not_copy_the_childs_reply` in `tests/invariants/test_issue_2491_steer_reply_copy.py`, with a passing no-steer control.
    - **Release notes list every known loss shape that moves to v0.30.x,** named limit or not, in user terms: the limits above; §3.5's case-1 multi-conflict loss (after a busy session end with no later ingest, two or more messages whose host timestamps conflict with stored copies can be lost, as in v0.29.2), a disclosed P1 limit with no pin; and #1037 (after a cold restart, a new turn with the same text in the same second as an earlier one, under a new platform id, is taken as that earlier turn and not stored).
    - **The other [P2] children** in §4 ship as they behave in v0.29.2 and fail this gate if the audit hits them.
    - **Surplus and other limits.** #1961 (a warm re-ingest after the host merges a carrier stores a duplicate), #1674 (unstamped replay copies after a restart; owned by P2, and P1 fix 2's durable cursor may reduce them), #2203 (an unstamped view rewritten after a cold-tail retry or by a resumed engine, stored again; a §3.5 P1 limit), #849 (after a restart before the reply, the unanswered prompt and the next one stored as one composite row next to the next prompt's own row), and the #2029 mapper (a rotation leaves rows unmapped and wedges compaction; nothing is lost), including its rotation re-send (after a held fit-only rotation a cold re-send stores the predecessors' rows again, each linked across the rotation chain; bar: no worse than v0.29.0 on the same shape). Each listing needs positive attribution from recorded provenance only: the ingest log line naming the route (warm cursor-0 ingest, restart replay, cold-tail retry, exit drain or composite path) plus both store ids. That recorder is a P1 deliverable (P1h PR5): one log line per ingest that stores rows, naming the route, the reconciliation's cursor and reason, and the stored store-id range, at a level the driven run captures; the gate kit parses it. Today the route and cursor live only in memory, so until the recorder ships no row can be attributed. A row whose attribution is ambiguous fails the gate as silent surplus (r3.8).
      - **#1961:** the row is the merged carrier row itself (LCM's summary carrier merged into a host user row), or it was stored by a warm cursor-0 ingest of a view that, with the carrier merge undone, is the session's rows stored before its first #1961 copy plus an append. The merge persists for the rest of the session, so a later view with any other mid-history insertion, removal or reordering does not qualify.
      - **#1674:** the ingest that stored the row is the first after an engine restart (the restart is in the log) and advanced the cursor past a replayed prefix (cursor > 0); a copy stored at cursor 0 ("persisted ambiguous delta", #2305's route) is never attributed to #1674. The view's rows before the copy match the stored rows in order (no mid-history insertion or reordering), and an earlier copy in the same session with the same identity (and tool_call_id) has a host stamp or `observed_at` while this copy has `observed_at` NULL. Meeting the stamp condition alone does not qualify.
      - **#2203:** one of the two §3.5 shapes only: the ended engine's exit drain stored the view again after a resumed engine rewrote it, or a rewrite after a cold-start retry was stored again (the route's log line), and the copy has `observed_at` NULL. A copy whose view also differs from the stored rows by a host insertion or reordering does not qualify (a #2305 insert drained through a retry route is not #2203).
      - **#849:** the row is a host composite of an unanswered prompt and the next prompt across a restart, and the next prompt is also stored as its own row. The restart machine's KNOWN_OPEN skip for #849 stays only while this listing does.
      - The receipt gives both store ids, the ingest log line and, for #1674, the restart, and it reports a count per limit.
      - **Exempted surplus bar:** rows listed under these four limits do not fail this gate while all of them together are at most 1% of stored rows in the driven run (the same scale as M3); above that, the gate fails. Any other silent surplus row fails it, #2305's mid-history-insert shape included (P1 makes those copies visible).
    - **Class D under uid `on`** (M16) moves with P2: the class D clause below is judged at the v0.30.x gate. In v0.30.0, uid mode stays `shadow`.
    - **Class D "P1 tables" and class E "P1 digest" (§4) have no P1 regressions of their own.** P1 ships only their tables and the salted digest; the rules those children need are P2, so §5 defers their judgement to the v0.30.x gate (class D under uid `on`, above; #758(a)'s residual is measured on the audit). The rc gate's "every P1 and G child" does not count them.
  - **The driven run (r3.8, owner ruling 2026-11-06).** Live Hermes sessions on a bench server, the agent's model driven by Codex (gpt-6.1-sol, low effort) or GLM, scripted to cover every reliability shape; the release manager runs it. No calendar soak: a run that misses a floor is extended until it meets it, never passed. Coverage floors, counted from the run's own logs and store, and stated in the receipt:
    - at least 200 turns and at least 10 delegated children;
    - at least 20 compactions, at least 5 of them on a session that is later restarted;
    - at least 10 restarts: at least 5 cold (the process exits and a new one binds) and at least 5 warm (the session ends and resumes in the same process);
    - at least 10 undo-and-resend turns;
    - at least 50 tool calls, at least 10 of which repeat an earlier call's name and arguments;
    - at least 2 host sources (for example cli and a gateway platform).
    - The receipt also states each source's host-uid coverage, counted per distinct message with a canonical host-uid binding, with copies reported apart (ruling A of 11-05), not per row.
  - **The parity audit's corpus is the driven run.** It must show 0 sessions with 0 rows, 0 exact-content deficits and 0 silent surplus (apart from rows listed under #1961, #1674, #2203 or #849, within the exempted surplus bar above, r3.8). Undo-retained rows (above, r3.9) are reported, not scored as surplus. The reference agent's recorded host views, replayed engine-direct, are a supplementary corpus scored by the same bars when available; the gate never waits on them. The reference agent passes host uids on most cron, cli, kanban and gui rows and few Telegram rows (#2237). Uid mode is `shadow`, so uids act only through the shadow-mode reads: copy exclusion, the tail-rewind veto (an incoming uid vetoes it in any mode), tool-segment binding and the NULL-stamp audit proof. Each corpus's receipt reports keyed and unkeyed rows per source.
  - Class D (v0.30.x gate, r3.8) is measured on the uid-capable reliability cell (upstream main), with its regressions green under uid `on`. If upstream main stops emitting uids, class D stays open, and the gate receipt says so.
  - The new delegated-child reliability cell is green, and every P1 and G child in §4 has a regression and it is green (a child with none fails the gate; none passes vacuously), except the strict-xfail pins of the named limits wherever they live (r3.8): #1525 (`test_undo_then_prompt`), #2543 (`test_a_busy_end_stores_the_final_reply_after_an_inline_block` in tests/invariants/test_issue_2543_cold_inline_block.py), #2547 (the `spillover-noext` and `tempdir-noext` cells in tests/invariants/test_issue_2539_offcurrent_marker_end.py), #2559 (a duplicate, not a loss; `test_an_identical_inline_payload_call_is_stored_once_across_handovers`), #2583 (`test_a_deeply_nested_argument_turn_is_stored` in tests/test_issue_2583_deep_nesting_pin.py), the #2172 anchor numerals (`test_the_anchor_reads_different_numerals_as_one_float`), #2124 (`plain_repeat` and `mixed_repeat` in tests/test_issue_1286_cleanup_rewrite_proof.py), #2172 (`full-pair`), #2474 (`test_ignored_placeholder_in_view_keeps_the_conflict` and the volatile-placeholder case of `test_volatile_placeholder_or_plain_ignore_keeps_the_conflict` in tests/invariants/test_p1e_cold_tails.py), #2203 (a duplicate, not a loss, §3.5; shape 1 is `test_resumed_session_that_rewrote_the_cold_view[False]` in tests/invariants/test_p1e_cold_tails.py), #588's unstamped copy set (a linked duplicate, not a loss, §3.6; `test_unstamped_fresh_bind_over_a_copy_set_stores_only_new_rows`), #849 (tests/invariants/test_identity_seeds.py), #2070 (`test_the_excluded_live_parent_refuses_its_child` in tests/test_issue_2070_live_parent_exclusion.py and the `ignored` clone and prototype cells of `test_stateless_rotated_parent_requires_delegate_identity` in tests/test_issue_1931_delegate_children.py; a surplus, not a loss), #2468 (`test_2468_a_late_call_does_not_store_an_unlinked_second_result` in tests/test_r6_form_b_and_2468.py; a surplus, not a loss), the pins of the 11-07, 11-08 and rc1-triage loss limits above (#7, #2116, #1428, #1519, #1563, #1837, #2377, #2110, #2422, #2440, #2452, #2482, #2259 and #2191, where pinned; #2422's is `test_a_view_that_extends_the_last_one_appends_exactly_the_extension` in tests/test_issue_2071_delegate_tail_anchor.py), the surplus-limit pins (#503, #2118, #2488, #2431, #2436, #2490, #2197's duplicate and #2491, and #2439's `test_a_restart_after_a_rejected_anchor_stores_nothing_again` in tests/test_issue_2439_second_restart_restore.py), and #1286's three visible-surplus pins. Those three are `test_cold_stale_proof_1286_does_not_store_carrier`, `test_restart_published_child_without_start_proof` and `test_restart_before_recompression_adoption` in tests/invariants/test_identity_seeds.py, with the restart machine's `RESTART_CHILD` and `RESTART_SUPERSEDED` entries in tests/invariants/test_exactly_once_machine.py. Their surplus is visible, so they meet P1 under M3. A P1 child that is itself one of these named limits is met by its pin, when the pin is strict (an unexpected pass fails the run) and fails on its named assertion. Any other behaviour such a child names still needs a green regression; for #2203 that is the stamped control `test_resumed_session_that_rewrote_the_cold_view[True]`. #2042's top-level part is not a v0.30.0 child (moved to v0.30.x on 11-08) and has no pin; r8's bar of 0 lost rows still applies to any Desktop-source session that r8 records.
  - **No child whose effect is loss stays strict-xfail at the gate** (an earlier revision allowed #1449, #1512 and #1566; none of the three has a strict-xfail pin in tests/ today, so their regressions are written with P2). Apart from the loss limits named above (r3.8 and the 11-07, 11-08, rc1-triage and rc5-triage additions), the only exception is a child whose trigger needs a host capability the audit host lacks (named), AND whose regression is green where that capability exists (a reliability cell or an engine-direct test). The receipt names both.
  - The disclosed limits are measured: M2 on the ACP-driven cells, where it can occur; M9 and the #758(a) residual on the audit. A hit during the audit fails the gate.
  - **M3:** visible-doubt rows are at most 1% of stored rows across the audit's sessions, and every one is listed by store id from the store's relation rows (the gate kit's M3 query). The doctor's per-session ledger listing (§3.9) ships with P2 (r3.8).
    - The numerator is rows stored with `possible_replay_of` or `generated_unproven`.
    - The denominator is rows stored in the audit window.
  - The P1 latency and lock bars hold.

## 5a. P2 rulings (classifier PR 1; acceptance before the P2 flip)
Sources: the r3.2 findings of the Codex reviewer (A) and of the Claude reviewer (C).
- A1: mark only occurrence-proven restamps on three distinct occurrences/descriptors from at least three distinct incoming rows per view, then rerun once without stamps; uid proof requires identity or an allowed alias equal to the latest revision, so edits do not count; `test_c_a1_fresh_restamp`, `test_c17_occurrence_proven_restamp`, `test_c_m14_uid_edits_are_not_restamps`, `test_run9_t2_one_row_cannot_supply_three_restamps`, `test_run9_t2_three_distinct_rows_positive_control`.
- A2: h2 needs m increasing matches among the first eight kept occurrences; h3 needs two increasing eligible uid matches in `on`; `test_c01_h2_and_c02_h3`.
- A3: older uid revisions never replay in `shadow` or `on`; inside-Window reverts supersede the latest revision, outside hits only carry doubt; `test_c_a3_revert`, `test_c03_a3_original`.
- A5 and C7/C10: pair NEW rows with same-identity unbound base entries in order; keyed reorders stand but empty their gap; `test_c04_a5_swap`, `test_c05_keyed_middle_and_c13_1449`, `test_c_crossed_and_clamped_placements`.
- A6 and C6: try the first stored-kind row, then the second only if no run starts at the first; never split before search; previous means newest ingest; `test_c06_a6_second_row_and_c08_previous`, `test_c09_c9_emission_and_c07_merged_prefix` (PARTIAL acceptance waits for PR 2).
- C8 waits: lazy per-gap migration after the lock probes (L2b); its anti-join includes unbound rows below the examined-through mark; coverage assertion in `test_classifier_twin`.
- Deferred P1f/P1g work stays in L2b: leaf/proof writers, legacy partial-chain cache and uid/revision merging; PR 1 changes no writer (purity: `test_a_purity_and_b_input_parity`).
- C9: every descriptor bind plans its first observed stamp, including run binds; L1 must add the conditional writer; `test_c09_c9_emission_and_c07_merged_prefix`.
- PR review 1: backfilled `observed_at` participates only in vetoes, never positive witnesses; `test_c10_observed_at_veto_only`, `test_c10_user_backfill_never_witnesses`.
- PR review 2: exclude superseded occurrences from rank-5 counts and take the visible revert path; code and x → x′ → x regression wait for PR 2; uid revert guard: `test_c_a3_revert`.
- C11 i waits: finalize the DP budget after the rank-5 benchmark (PR 2; PR 1 cost probe: `test_e_cost`).
- C11 ii: M14 uses occurrence proof rather than differing identities/stamps; `test_c_a1_fresh_restamp`, `test_c17_occurrence_proven_restamp`.
- C11 iii: collect complete segment mappings and all row pairs, accept only unique levels among maximum increasing sequences; `test_c11_same_stamp_twins_uniqueness`, `test_c_c4_name_elision`.
- C11 iv: supersedes pairing uses the newest ingest vector even with history base; pairing code waits for PR 2; selector: `test_c06_a6_second_row_and_c08_previous`.

PR 1 returns plans only: no engine wiring, PARTIAL acceptance or rank-5 alignment. Deferred rows store all incoming bytes with `possible_replay_of`; discovery precedes the single segment cut. A cut keeps the original head/base and reports only the committed run. Outcome reasons `deferred` and `segment` take precedence over rejection reasons. See `tests/invariants/test_p2_classifier.py` and `tests/invariants/test_1232_classifier_twins.py`.

A cut whose assistant precedes the run start removes the entire run and its later replays (`test_c_segment_cut_before_run_start`). C1's 504 non-skipped executions split into 288 fully asserted and 216 cold, ledger-off, partial-coverage executions (72 per cold shape). The latter retain stored-row and third-view checks; their full loss/silent-surplus bar belongs to pre-ledger L2b. The suite asserts that no other C1 class has partial coverage. PR 1's pure classifier remains outside the turn-path file map until L1 wires it; its four-fixture local cost bar is marked `latency` and excluded by CI's `-m "not latency"` selection; the 50 ms bar binds only with `LCM_E_COST_BAR=1` on a declared quiet host.

L1 integration obligations: map uid intents to `add_host_uid_bindings`, observations to `add_stamp_observation`, adoptions to `set_emission_state`, neighbours to `plan_ordinals`, and resolved vector entries to `write_view`. C9 needs a conditional stamp writer; `set_emission_state` does not write stamps. Establish neutrality of oracle cache fills in shadow runs and assert ledger-off engine behavior unchanged on all 448 source cells. The twins establish their distinct-occurrence stamp model, not arbitrary stamp-collision safety.

## 6. Decisions (the release manager decides; review may challenge them)
- **M1 Lineage:** §3.8, keyed by the persisted host_uid key (A8), with the five-step provisional merge.
- **M2 Identical unkeyed re-send:** REPLAY, disclosed. It extends to re-growth after a shrink and to an identical overlap in migration or a full-history replay, and is measured on the ACP-driven cells.
- **M3 Duplicate budget:** a tie stores its rows and never skips them. Visible-doubt rows are at most 1% of stored rows (numerator and denominator in §5), and every one is listed: by the gate kit's relation query at v0.30.0, by the doctor (§3.9) from P2.
- **M4 Digest:** salted and pre-redaction, no catalog versioning. The salt lives in the same file.
- **M5 Locking:** classify and commit under one `BEGIN IMMEDIATE`. Classifying against a snapshot, and classifying again when it changed, is the fallback. Since r3.7 it is shelved: it becomes due only if the §5 busy bar fails. The UNIQUE indexes are the backstop.
- **M6 Retention:**
  - Binding, uid, revision and emission rows are kept forever.
  - Stamp observations are capped at 4 per occurrence and kind.
  - View vectors keep the last 2 of each kind.
  - The doctor and the source mapper become ledger readers at P2; store_complete after the gate.
- **M7 View model:** not declared.
- **M8 Rollback:** per-lineage marks, written by every writer of what they cover, plus migration mode. Legacy identity-only writes are read directly (§3.6).
- **M9 Session-end kill window:** accepted, narrowed and measured. A hit during the audit fails the gate (§3.5).
- **M10 Generation model:** one vector per ingest and per emission. A generation is an emission epoch. A refused emission is never a base. Rank 5 aligns each gap against the lineage's kept bindings (§3.4.5).
- **M11 Write rule:** the ledger records only stored rows, uids and revisions, emissions, relations and new stamp observations (§3.1).
- **M12 Admission:** class G is in scope (ROADMAP v0.30.0) and is a gate prerequisite. It is a separate child, not part of the ledger.
- **M13 Refactor moves:** not prerequisites (§5).
- **M14 Key order and stamp policy (new):**
  - The key order is uid > stamp > tool_call_id > position, and a known stamp disagreement vetoes ranks 3-5 (E2b).
  - A lineage whose views re-stamp rows is marked stamp_unreliable once, and for good, and its stamps then count as missing (#1511).
- **M15 Phase split (new):** P1 keeps today's decisions apart from four named effective fixes. The classifier and migration's alignment are P2 and run in shadow first (§5).
- **M16 Uid modes (new; config.py:254-267):**
  - `off`: no uid capture and no uid reads.
  - `shadow` (today's default): bindings are written, and rank 1 is computed and logged but never used to skip.
  - `on`: rank 1 decides. Today `on` behaves exactly like `shadow`; P2 gives it this meaning, and the default flips to `on` under the P2 bar.

**Next:**
1. Phase P1 is implemented against this design, in its own issue (linked from #1993).
2. The G child (#1931) gets its own spec.
3. The P2 issue's spec review closes the §5a items, each with a named regression, before the P2 flip.

## P1c-1 shadow emission writes

The shadow ledger records fresh summary, carrier, recovery and objective (as
`scaffold`) descriptors from the exact list returned by that compress call.
It does not yet participate in classification or alter commit proofs or stored
messages. Unlike L5-8's eventual every-return writer, it writes no emission on a
bypass, an identical-list return, hidden-only or carried-only output, a raise,
or a gated-off proof without a separately bound fit carrier.

Each emission view includes every returned row. Host rows, rewritten host rows
and carried generated rows have no ref (flag 8); only this call's fresh generated
rows reference emission ids with the descriptor flag. Source ids remain `[]`
and `next_occ_id` remains NULL. The descriptor digest covers the full returned
row and matches a later ingest only when the host returns it verbatim; merged
recovery and host-appended suffixes require the later span-matching work.

The exit write and handle-scoped signals own separate transactions, skip an
already-open transaction, and bound SQLite reservation waits to 100 ms. Ordinary
ledger exceptions warn once per failure counter per engine and leave compress
output unaffected. A `BaseException` rolls back and propagates, replacing a
pending return; foreground budget finalization still runs.

Keep-2 pruning leaves emission rows behind and a refused vector can evict the
last adopted view. Adoption is limited to the two verified boundary continuation
exits; other exits leave proposals unadopted and count them. The immutable handle
is process-local: after restart, unsignalled vectors remain `proposed`. These
limits remain for P1c-2, P1d and P2; this slice does not repair them.

## P1c-2a pending-emission mark

An attempted exit write that fails, is busy, or skips an already-open transaction
keeps its complete pre-ref payload in a process-wide locked registry. Preparation
failures, not-ready stores, salt changes and no-descriptor exits do not mark.
The key is `((store.db_identity, salt), lineage)`; the identity is fixed at open
and unique per `:memory:` store. Each key keeps the newest two payloads and
counts an eviction. Copied files and re-keyed stores are distinct.

The next ready foreground ingest of that store, from any engine, claims pending
entries after BEGIN IMMEDIATE and retries each in its own savepoint before
classification. The registry lock never spans store or SQLite work. Salt changes
drop stale entries. Claims exclude concurrent attempts; rollback (including a
busy retry or interrupt) releases them; successful entries settle immediately after
COMMIT, while callbacks count `ledger.emission_retry_ok` and
`ledger.emission_recovered_provenance_only` once per recovered entry.

A retry-recovered emission is provenance only: it inserts the same descriptors,
but writes no emission view, receives no handle and takes no host signal.
There are no deferred signals or supersession flags. A signal without a matching
live handle counts `ledger.emission_signal_unmatched`. Live exit views and their
handle-scoped signals keep the P1c-1 behavior, including adoption only at the two
verified boundary continuation exits.

The retry savepoint records `emission_recovered:<lineage>` in `ledger_meta` as the
numeric maximum of its existing value and the retry's `view_seq`, using the
persisted session lineage when present. The mark commits or rolls back with the
descriptors. Shadow-mode `on_session_start` calls ledger setup when an
already-ready store lacks `emission_provenance_floor`. Setup records it once
with `INSERT OR IGNORE`, from the current `view_seq` counter, in its own
transaction, immediately after initializing the counter. Fresh ledgers get 0.
A store without the key treats the current counter as its floor until it is
recorded. Ingest, retry and compress add no floor SQL.
Historical recovered views cannot be distinguished from old live views, so every
pre-floor emission remains ineligible until a newer live exit write commits.

P1d will read `ingest_ledger.emission_candidate(conn, lineage)`; nothing calls it
on the operating path yet. It reads the newest emission view, its state, the
recovered mark and the floor in one SQL statement. It returns that view with
`usable` only when its state is `proposed` or `adopted` and its sequence exceeds
both the recovered mark (if any) and the floor. Otherwise it returns no view with
`none`, `refused`, `withheld_recovered` or `below_floor`; it never falls back to
an older emission. Before a floor exists, the current sequence is the conservative
floor. The single statement has a consistent snapshot outside a transaction;
inside the caller's transaction it also sees that transaction's own retry writes,
so a same-transaction retry already withholds the candidate. It never reads the
process registry. Withholding falls back to today's cursor choice and tail matching.

The ten #2112 windows close as follows:
1. A refusal after retry insertion is unmatched; recovered descriptors have no candidate view.
2. A refusal between settle and publication cannot find or later acquire a recovered handle.
3. Recovery by another engine never restores a handle to either engine, so the originator's refusal cannot make recovered data eligible.
4. Provisional-lineage drift cannot create a view, and the retry mark uses the persisted lineage.
5. Cross-process retries durably raise the high-water mark, withholding older live candidates without process memory.
6. Partial failures cannot reorder views because retries write none, and the recovered mark uses a numeric maximum.
7. An exit-write interrupt registers the payload unless readback finds the emission view and exactly this write's ordered descriptor pairs, then propagates unchanged.
8. A rollback cannot clear another store's supersession flag because those flags no longer exist.
9. Publication only counts recovery; it neither reads supersession flags nor restores a handle outside the transaction.
10. A session reset cannot retain a deferred signal because no pending entry stores one.

After the owner finishes, a non-`Exception` interrupt reads back the emission
view by lineage and this write's allocated `view_seq`, plus the `ledger_emissions`
`(output_index, descriptor_digest)` pairs ordered by `output_index`. Only an
existing view and an exact pair match, including count and order, prove COMMIT;
a peer's different write at a reused sequence registers the failed payload.
The read helper uses at most two SELECTs under the store write lock, with no write.
An open transaction skips readback and leaves the commit state unknown.
A failed readback, open transaction or unallocated sequence registers conservatively;
an extra recovered sequence can withhold a candidate, but cannot make a
recovered emission eligible. The original interrupt always propagates unchanged.
Ordinary exit writes add no readback or transaction arguments.

Inside the ingest ledger savepoint, a stored row matching a still-pending
descriptor in this store and lineage gains one `generated_unproven` relation.
Only entries successfully retried by this attempt are excluded; claims never
hide pending entries. Pending matching keeps the full-entry digest for composites.
P1c-2b also flags every stored row whose protected storage payload, or the
remainder it was protected from, carries an
existing LCM generated marker (§3.3), independent of descriptors and pending
state. The union is written once per stored row, before ordinal planning;
`ledger.skipped_crossed` therefore retains relations and committed counters.
Classification and compress output remain unchanged; rows today's classifier
skips get no relation. A fail-open rollback (`ledger.write_failed`), ledger off,
a store that is not ready, read-only or has a changed salt still skips relations.
Session-end tail stores (P1e), mid-row markers outside the joined rule and the
externalized over-cap tool-result stub remain accepted gaps. The process mark is lost on restart; the byte recognizer is not.
P1f writes merge `possible_replay_of` pairs (§3.8); per-ingest and tail relations remain deferred to P2 unless the P1 gate needs them (§5).
