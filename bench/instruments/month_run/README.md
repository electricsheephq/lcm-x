# A made-up month for each kind of user

One command plays a month of chat through the real engine at default settings (but for the time limit of `lcm_recall`, ten minutes here), for a few made-up people, and says in
numbers what each of them would get: messages stored, texts for days, weeks and months, facts under the right day,
facts found by search, the section in the system prompt, and errors in the log. It also prints which feature was used on
which day. No network, no model, no key. The ordinary test plays all five people, one test for each (up to 2 processor
minutes, `new-york-busy` about 5).

```sh
python -B -m bench.instruments.month_run.run --work "$OUT"                       # all cells, against recorded.json
python -B -m bench.instruments.month_run.run --work "$OUT" --cells new-york-quiet  # one cell
python -B -m bench.instruments.month_run.run --work "$OUT" --write                # store these numbers as the new measure
python -B -m bench.instruments.month_run.run --work "$OUT" --tree GOOD BAD ...    # commits or folders side by side; the first is the measure
```

Exit code 0: as recorded. 1: a number got worse, or has no record; with one tree also if it got better. 2: no valid run (a tag is missing, the disk is
full, the program broke). **A gain is red too**, until `--write` records it: otherwise its later loss goes unseen. Each red line names the
number and the feature; the command that plays the red cells again stands at the end.

`81/135` means reached of possible. Such a number got worse if its share fell and more is missing than before (31 of 32
after 32 of 33 is the same, one is missing), or if far less was possible than in the record. How far a number may move without
a word stands in `NUMBERS` in `run.py`: as far as a harmless change moves it, another size of the summarised pieces. Many may
not move at all.

`--work` must lie outside the repository. The cell with an older store needs the tag `v0.34.2` in the clone. Until the first
restart that release answers, also the first questions. The older-store cell updates at 06:45 in Bangkok.
Its upgrade checks ask for today, yesterday and last week. They check each window, require every planted fact for
today and yesterday, and check that no answer tells a fact outside the window. The week answer has a response
budget, so the check also records how many of the 35 facts it gives at each moment.

## Who is played, and for which fault

| Cell | Who | The fault it is there for |
| --- | --- | --- |
| `bangkok-slow` | about 40,000 tokens a day, a model that reads 1,000 tokens a second and writes 25, a new store | days that come late or not at all with a slow model; compactions that never get done, because each new engine has to learn again how slow the model is (#3953); the day that ends at 07:00 (#3280) |
| `new-york-quiet` | one short message a day, a model that answers in 20 seconds | a chat that never needs a compaction gets no texts (a known gap); the evening that counts as the next day (#3280) |
| `utc-slow-older` | in Bangkok, with a store made by v0.34.2, which counts in UTC days for the first ten days | local days from the first minute after update, after one compaction, and one week later (#3280) |
| `bangkok-several` | as the first with a quick model, but three new chats a day, each too short for a compaction | facts of earlier chats that `lcm_recall` doesn't find (#3864); chats too short for a compaction, which get no texts |
| `new-york-busy` | eight tool steps in each turn, the slow model, and one night without any | a compaction in the middle of a turn, long tool results, and texts that don't come back after the night. It shows compactions that never get done best: without the repair of #3953 only 6 of its 20 days have a text |

Everybody writes for 33 days, restarts twice (`new-york-busy` 21 days with one restart, because its days take the machine longest), and tells facts at 00:20, 06:30, 12:40, 19:35 and 23:40 of their own day.

## What the numbers mean

| Number | Meaning |
| --- | --- |
| `lost`, `extra` | messages that aren't stored word for word, and rows nobody wrote |
| `days`, `weeks`, `months` | those with a text, of those that are over and hold a message, on the last evening |
| `ready when asked` | the same for all three, added up over every moment somebody asks: a text that comes a week late costs here. When the day ends counts too: with the person's own days instead of UTC's, more is missing at 00:40 and 06:50 without any text being late |
| `facts in days`, `weeks`, `months` | of the facts told in those periods, those that stand in the period's text |
| `requests`, `worker minutes` | the background worker's requests to the model and its time in them; a change counts only if it is also one for each text, and more than 15 in 100. Without any text, every request more is red |
| `today`, `yesterday`, `a date`, `7 days` | facts of that day (the person's own) that `lcm_recent` gives, or that it points at and `lcm_load_session` or `lcm_expand` then opens; asked every third day at five times, two of them between midnight and 07:00 |
| `30 days`, `last week`, `last month` | the same, but only what stands in the answer itself |
| `in one step` | of the facts of the first four, those that stand in the answer itself |
| `of another day` | answers that hold a fact of a day that wasn't asked for. Not 0 for a person in UTC either: a day of more than 24,000 tokens is made from summaries that cross midnight, and `lcm_recent` shows such a summary as long as the day has no text. When the first texts appear there is nothing to compare it with: a line that begins with LOOK gives the number |
| `by words`, `recalled`, `evidence` | up to 10 facts on each day of questions, each at least five days old: found by `lcm_grep` with the name, by `lcm_recall` with a question, by `lcm_expand_query` with both |
| `answers by words` | five answers of the agent, as old, found by `lcm_grep` |
| `message opened`, `chat opened`, `summary opened`, `described` | for each of those facts, the first message and the first summary among the hits, opened with `lcm_expand`: the fact is there; the same for the chat around that message, opened with `lcm_load_session`; and `lcm_describe` knows that summary. No hit counts as not opened. A summary's first page doesn't always reach the fact, and with several chats the first message is often a like fact of another one |
| `compactions` | how often Hermes called for a compaction, whether it got anything done or not; a change under a tenth doesn't count |
| `prompt` | turns in which the model was sent the newest message and the answer before it word for word, and a summary as soon as an older message is missing |
| `facts in the prompt` | facts of the open chat that still stand in what the model is sent, in a message or in a summary |
| `section` | turns with the plugin's section in the system prompt, which Hermes writes for a new chat and after each compaction |
| `same date` | "today" of `lcm_recent` is the date Hermes writes into the prompt |
| `errors` | errors, and exceptions the product went on after, at every level of the log. An exception that is only named in the words of a line doesn't count: on `main` those are failures of the summary model and parts of Hermes the stand-in lacks |

**The table of days** has one line for each feature and one mark for each day: `+` it gave what it should, `-` in part, `!` not at all,
`.` not used. A text stands on the day it was last written, not on the day it is about.

`recorded.json` holds the numbers of `main` as they are. **A number there isn't a goal.** What is known to be wrong stands
under `known gaps`, with its issue if it has one.

## How it works

- `play.py` plays one stretch from a start to the next restart in a process of its own. The product's engine, hooks, tools
  and background schedulers run unchanged. Hermes is a stand-in for the parts of Hermes 1.0.7 named below. Its list of messages
  after a load was compared with the one Hermes' own code gives, key by key; what is still missing are the ids of tool calls.
  - After an hour of silence the chat's agent is gone, and its engine with it (`_sweep_idle_cached_agents`). Most messages here meet a new engine.
  - The list of messages is read from Hermes' database again for every message. Ids come back, times only on the person's messages.
  - Any list that a compaction gives, with a summary or only cut to fit, is stored as the chat. The summary becomes a row with an id and a time of its own.
  - A stop or restart ends the chat (`on_session_end`) if its agent is still there. Rows are counted after that.
  - Two messages of the person in a row are joined, when the chat is read and before each request. The summary counts as one of them.
  - The plugin finds a `state.db` with its chat and the module that tells it of the ids. Without them it takes the host for an old one.
- `clock.py` is one made-up clock for the chat and the workers. Only one thread runs at a time: the one whose time comes
  first. So a compaction and a day's text overlap as they would for a person, and every run gives the same numbers, on macOS and
  on Linux.
- The stand-in for the model keeps every planted fact it is given, as far as its answer reaches. It never sorts facts by day,
  so a fact under a wrong day was handed to it under that day.
- The month lies in 2031. SQLite's own clock can't be moved and the search ranks by age, so all ages are 0, this year and next.

## What it doesn't show

- What a real model writes, or whether an agent asks at all. Lengths are measured, words are filler.
- The time limit of `lcm_recall`. It counts real seconds, so it is set to ten minutes here.
- Real time: how long the product itself computes, waits for a lock, or blocks a turn. Its own work takes no time here.
- Hermes itself (`bench/instruments/reliability` runs its real loop), several people on one store, search by meaning, Windows.
- Our own summary, stored as a message of the person after a cut without a summary and a new engine (#1286). It takes a model that is away
  for long. The slow models here led there until #3953 was repaired; now no month needs such a cut. Should one do so again, `extra` turns red.
- The end of the queue for older days once its time is over (#3835): taken out of `main` of 26 December, no number changes.
- What a new engine puts right after an hour of silence: a summary model that stays paused for too long, a message missing from the word index.
- The time limit of #3903. The models here answer each request of a day or week within the old 120 seconds too. A limit that is
  too short for them does turn it red.
- The second request of a week or month after two failed ones in a row (`_BuildRoutes`, #3863). It takes a model that keeps failing the
  first request, and none of the models here does. `tests/test_issue_3666_first_level_new_stores.py` plays it.
- A person who asks only exists where a cell says so (`asks`). Elsewhere the answer is read without the work that a question
  starts in the background, because that work repairs what the cell is there to show.
