# Compaction flow and token counters

LCM-X starts a threshold sweep when prompt pressure reaches the trigger. An
optional depth target can stop the leaf passes while older raw rows are still
in the view. The summary block has its own budget, and assembly and exit fit
apply their own limits.

```mermaid
flowchart TD
  subgraph WP["Whole prompt the model receives"]
    L1["1. Fixed load: system prompt, tool schemas, injected files (host-owned, re-sent on every request)"]
    L2["2. Summary block (LCM-X; summary-prefix budget: LCM_SUMMARY_PREFIX_TARGET_TOKENS when positive, else a share of the window when LCM_SUMMARY_PREFIX_TARGET_RATIO is set, else one leaf budget capped at a quarter of the trigger)"]
    L3["3. Raw rows and the protected fresh tail"]
  end
  ING["Turn end: ingest stores the new rows"] --> HG{"Host gate, counter A: host prompt figure >= trigger share of the window?"}
  ING --> PF{"Preflight, counter B: LCM-X count of the message list >= trigger, or a cleanup is due?"}
  HG -->|no| REQ["Request goes out unchanged"]
  PF -->|no| REQ
  HG -->|yes| CMP["compress()"]
  PF -->|yes| CMP
  CMP --> SF{"Stub-first exit, counter A' (list + fixed load): free cuts reach min(built-in target, depth target)?"}
  SF -->|yes| OUT
  SF -->|"no; free cuts staged when they reach the built-in target"| PC["Condense the summary block first if it is over its budget"]
  PC --> LEAF["Leaf pass: summarise the oldest chunk outside the fresh tail, or promote a prepared leaf"]
  LEAF --> STOP{"Stop? Counter E: host figure minus tokens freed so far"}
  STOP -->|"E plus reserves <= depth target"| CN["Condense the summary block to its budget"]
  STOP -->|"raw prefix drained"| CN
  STOP -->|"time or pass budget spent"| ASM
  STOP -->|otherwise| LEAF
  LEAF -->|"first leaf not stored, free cuts staged"| FB["Return the staged free stub-first cuts, as ratio 0 would; depth target unmet"]
  FB --> OUT
  CN --> ASM["Assembly: summary block, raw rows, fresh tail"]
  ASM --> FIT["Exit fit, counter A': window and exit cap only, never the depth target; drops only rows a summary covers"]
  FIT --> OUT["Return the list; the host commits; status reports target, fixed load, whole prompt after, met or not"]
```

| Counter | What it measures | Where |
| --- | --- | --- |
| A | Host-reported prompt size, including fixed load | `should_compress()` reads the host figure |
| B | Tokens in the message list | `should_compress_preflight()` calls `count_messages_tokens()` |
| A′ | The measured list plus fixed load | `_stub_first_exit()` and survival fit use `_survival_measure()` and `_survival_host_overhead()` |
| E | Pass estimate after the net savings from leaves and, with an active depth target, condensations | `_prepare_compression_sweep()` initializes it, `_admit_leaf_and_adopt_replay()` adjusts for a resumed prefix, and publication credits the savings |

The depth check adds the proactive recall budget when recall is enabled. It
also adds the observed fixed load when the host supplied no prompt figure for
this pass. Status measures the final list, including any recall block, and adds
fixed load.

A retry can stop as soon as it adopts a committed prefix that meets the depth
target. It then returns the adopted summary and skips post-leaf condensation.

While the depth target is active, the sweep scales positive token savings using
the host prompt figure minus the booked fixed load, divided by the LCM-X count
of the input list. The scale is clamped to 1–4 and defaults to 1 when the host
figure or list count is missing. Increases use the unscaled token count.

With an active depth target and the resolved foreground defaults (60 s soft,
120 s hard), a sweep that has stored a leaf or condensed node can admit
additional calls while its estimate stays above the depth target. A call the
base budget would refuse gets a timeout of 85% of the smaller of the configured
summary timeout and the time left to the catch-up bound (the start of the pass
plus 210 s, minus the greater of the finalization reserve and 20 s), and it is
admitted only when its estimate fits that timeout. Pre-leaf condensation keeps its leaf reservation and credits the frontier
saving before the first leaf check. Each stored post-leaf condensation group
refreshes the estimate and closes catch-up as soon as it reaches the target.
Forced, overflow and recovery passes, non-default foreground settings, and
passes with the ratio unset or zero use the base admission budget.

## Prepared leaves: preparation, match and refusal

Background leaf preparation (`background_leaf_prep_enabled`, off by default)
summarises chunks of stored rows between turns, so that a later pass can
publish them without a model call. A prepared leaf is used only when the pass
would have built the same leaf itself. Otherwise the whole prepared chain is
dropped and the pass summarises that range in the foreground, as it does with
preparation off.

```mermaid
flowchart TD
  subgraph BG["Between turns: background preparation"]
    T["Turn end: ingest stores the new rows"] --> P{"Preparation on, no turn in flight, no ignore patterns, and the host prompt figure at or above the preparation line (trigger minus 15% of the window)?"}
    P -->|no| IDLE["Nothing is prepared"]
    P -->|yes| SL["Take the oldest whole chunk of stored rows above the frontier. It ends at a unit boundary and never reaches into the fresh tail"]
    SL --> G{"Preparation's own call limit: a call left in this window, and at least two foreground calls left?"}
    G -->|no| WAIT["Stop until the window or the backoff allows a call"]
    G -->|yes| SUM["One summary call. Keep the prepared leaf in memory with the store ids it covers and a digest of those rows"]
    SUM -->|"until the low-water mark plus one chunk is covered, at most 16 leaves"| SL
  end
  subgraph PASS["At a compaction pass, decision extraction off"]
    C["A prepared chain starts at the frontier"] --> F{"Same session and same summary route as at preparation?"}
    F -->|no| REF
    F -->|yes| M["Probe the leaf against the host list: walk to the slice's last stored row. The walk is not cut by the foreground token budget and never enters the fresh tail"]
    M --> Q1{"Would a leaf here consume exactly the slice's rows?"}
    Q1 -->|no| REF
    Q1 -->|yes| Q2{"Does every tool call keep its result on the same side of the cut?"}
    Q2 -->|no| REF
    Q2 -->|yes| Q3{"Is every host row that would be removed represented in the prepared summary's sources?"}
    Q3 -->|no| REF
    Q3 -->|yes| RC["Build the real leaf input and run the same three checks on it"]
    RC -->|fails| REF
    RC -->|passes| DG{"Do the stored rows still match the digest taken at preparation?"}
    DG -->|no| REF
    DG -->|yes| PUB["Publish the prepared leaf: no model call, the frontier moves"]
    PUB -->|"next prepared leaf"| F
    REF["Refuse: drop this leaf and the rest of the chain, log the reason and one detail line"] --> FG["The pass summarises that range in the foreground"]
  end
  SUM -.->|"ready chain"| C
```

Prepared leaves are published before the summary block is condensed. They live
in memory only, so a restart discards the chain and the next turn above the
preparation line prepares it again. Preparation does not run for a window
whose preparation line is at or below 30% of the window.

| Log line | Meaning |
| --- | --- |
| `LCM background leaf preparation call: ... leaf=N ... outcome=accepted` | One preparation call finished; `leaf` is its place in the chain |
| `LCM summary spend guard tripped: N calls within ...` with N equal to `background_leaf_prep_max_calls` | Preparation's own limit was reached. Preparation stops for `summary_spend_backoff_seconds`; foreground summaries are not affected, although the line names the summarizer |
| `LCM promoted N prepared leaves: tokens_freed=...` | The pass published N prepared leaves |
| `LCM prepared leaf promotion rejected: reason=... leaves=N` | A chain of N prepared leaves was dropped |
| `LCM prepared leaf refusal detail: site=... slice=... tried=... first_diff=...` | Which row refused the chain and which check it failed (`site=match` for the probe, `site=input` for the real leaf input) |

| Refusal reason | What it means |
| --- | --- |
| `host_unit_split` | The probe or the real leaf input failed one of the three checks in the diagram. The detail line's `tried` field names the check: `unequal` (the rows a leaf would consume are not exactly the slice), `tool_group` or `removed_tool_group` (a tool call would be separated from its result), `row_unrepresented` (a removed host row is not in the prepared summary's sources) |
| `frontier_moved` | The prepared leaves no longer form a chain from the current frontier |
| `binding_changed` | The prepared leaf belongs to a different session than the one being compacted |
| `route_fingerprint_mismatch` | The summary route or its settings changed after the leaf was prepared |
| `coverage_digest_mismatch` | The stored rows the leaf covers changed after it was prepared |
| `fence_conflict` | Another publication took that position first |

The tool-group check treats a call and its result as one unit. It follows the
rows the leaf reads, including stored rows the host list no longer shows, and
then the host rows after the cut up to the next user or system row. It refuses
when a result would stay in the list without its call, or a call without any
result. A refusal costs the prepared chain for that pass only: nothing is
removed from the store, and the foreground summarises the same rows.
