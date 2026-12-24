# One battle store, and tests that crawl their own data

> Lines starting with `>` are protocol. Follow them, never edit them.
> This plan is deleted once complete. Nothing outside it (docs, code, comments)
> may name it, its phases or its sections, or otherwise stop making sense
> without it.

**Goal:** Keep every collected battle once, in one compact store shared by all crawls, instead of a database, a raw file and a training file per crawl. Replace sealed test windows with tests that crawl fresh battles when they are run.

## Handoff

> Scratch, not record — clear it when you complete a phase, never fold it into one.
> Phase done: `Next: Phase N`, nothing else.
> Plan done: `Plan complete`.
> Need the user: `BLOCKED: <question-for-user>`, stop.
> Mid-phase: load the `handoff-check` skill and follow it.
> Resuming: if a load block is present, run the handoff loader on this file first,
> and read nothing its output already gives you.
> Disagrees with the phase tags? Stop and surface it to the user.
> Update it as your last action before your final message, every session.
> # Handoff Rules
> Always follow these rules. Sometimes the user will say "handoff rules"
> in their message which you should substitute for the rules themselves.
> The first thing you do after reading this file is say "Handoff rules applied".
> Every time you start a new (not initial) subtask you MUST output one line each for the following:
> 1. What is the phase's current step, in the plan's words?
> 2. Is the work you're about to do that step, or is it a new problem it uncovered?
> (May or may not benefit from handoff)
> 3. Would a handoff cost less? Estimate the requests left in the phase (every tool
> call is one) and what the next session would need to load. A handoff pays off
> when requests left × (your context − what it needs) > factor × (what it needs + 20k)
> (factor is the session model's cache write/read price ratio: 25 for Codex GPT-6.1 Sol,
> 40 for Opus 5.5's 1-hour TTL; the 20k is an estimated new session's fresh start).
> (If it pays off then hand off, continuing regardless requires user approval)
> When you have run the handoff check, its verdict answers this instead of your estimate.
> 4. Your rationale for why you are/aren't handing off.
> Being "nearly done" counts only as a number of requests left: estimate it, never assume it.
> Begin your final response by repeating 1-4 for each time you did the check, and if there was
> a time that you failed to check.

Next: Phase 1

## Global context

> Constraints, decisions and user rulings that bind more than one phase. One
> line each, tagged with the phase that produced it. Keep it current: fold a
> reversal into the entry it reverses, and delete entries that no longer bind
> any remaining phase. A user's answer to a BLOCKED question is recorded here
> before work resumes.

- [Planning] User ruling: data is centralised, not split by crawl. A battle already in the store is never saved again, whichever crawl finds it. What we need to know about the crawl a row came from is still kept.
- [Planning] The stored unit is one player's deck in one battle, identified by the existing `#TAG_<battleTime>` ID. A battle can therefore have two rows, one per player. A saved deck never changes, so exports can be repeated.
- [Planning] Skipping a known deck still records a sighting: which crawl saw it, in what order, when, and the `log` details. Without this, a crawl's data would be skewed towards whatever earlier crawls missed. A crawl has at most one sighting per deck, its first, and only of decks that pass its filters. Players found in known battles are still queued.
- [Planning] User ruling: nothing is sealed. A model is tested on a normal crawl made when the test runs, limited to battles newer than the data the model was built from. No vault of held-out players, no date line, no ID lists, no one-deck-per-player rule: all were considered and rejected as harder to think about or unnecessary.
- [Planning] The store is `data/datasets/battles.sqlite3`, git-ignored with its `-wal` and `-shm` files. Automated tests use a temporary store and never open this one. Nothing committed to the repo may contain player tags.
- [Planning] Storage must be lossless: a stored deck reads back as the same observation, meaning equal `canonical_source_line` output (Python's `==` treats 1, 1.0 and True as equal). Python 3.10 is supported, so compression is limited to the standard library (zlib, lzma), not zstd.
- [Planning] Sizes: `data/` holds 58 GB, of which 53 GB is `data/datasets/.collection/*.sqlite3` at about 4.7 KB per deck. Payloads average 3.8-4.0 KB of JSON and shrink to 350-390 bytes with zlib level 6 and a 32 KB shared dictionary, at about 10,000 rows/s on one core. The crawl saves about 2,500 decks/s.
- [Planning] C: had 84 GB free on 24 December 2026, E: 316 GB. The store can grow to 50 GB with the old files still in place, leaving about 34 GB, so nothing needs deleting early. Old files are deleted only in the last phase, after verification and the user's explicit approval.
- [Planning] No crawls with the old collector once the import has run, until the crawler writes to the store.
- [Planning] User ruling, 24 December 2026: implement this plan autonomously and block only on what would be expensive to get wrong. Agents therefore run long commands themselves, which replaces the rule in `AGENTS.md` about handing them to the user for this plan. The one planned block is the deletion in Phase 6.
- [Planning] Any command that may outlast the session must be resumable, log to a git-ignored file and run detached. A process started with `Start-Process` was once killed with its agent session; `Invoke-CimMethod Win32_Process Create` starts one that survives. If a session ends before the command does, the handoff names the log, the process ID and the resume command.
- [Planning] User ruling, 24 December 2026: once the plan is done, an indefinite Ranked crawl starts, and only the store passing 50 GB in total stops it. Phase 4 builds what it needs. Starting it is not part of any phase.

## Phases

> Tag a phase `[in progress]` when you start it, `[done]` when its Verify
> passes. Untagged means untouched.
> Work until the current phase is done, then stop; do not start the next one.
> REMEMBER!! If most of your context is no longer relevant to the rest of the
> phase and much of the phase remains, load the `handoff-check` skill and follow it.
> Verify passes: load the `phase-done` skill.
> A future phase that turns out wrong is edited only with the user's approval.

### 1. A store module saves and returns decks compactly

**Outcome:** A new module under `clash_predictor/data/` owns the store: it creates it, adds decks, records sightings and streams observations back. Nothing uses it yet.

**Steps:**
1. Design the schema around four things: decks (unique per player and battle time), sightings, crawls (unique name, settings, filters, dates, stats, status), and per-crawl working state (player queue, checkpoint). The fields that exports filter on (battle time, mode, battle type, arena, trophies, and both the owner's and the battle's league, since the league filter falls back from one to the other) are real columns.
2. Move static card details (name, icon URLs, rarity, elixir, maximum levels) into a table stored once per distinct version, if measurement shows it beats dictionary compression alone. Compare both on real rows and keep the simpler one unless the gain is clear.
3. Adding a deck is one operation that saves it if new, records the sighting if it is this crawl's first, and says which happened.
4. Let two crawls and a reader use the store at once: WAL, a busy timeout, and write transactions that open only to write a finished batch. Compressing, fetching and waiting happen outside them.
5. Add a backup command that makes a consistent copy to a given path while the store is in use.
6. Add the store and its `-wal` and `-shm` files to `.gitignore`, which does not cover them today.

**Verify:** `python -m pytest` passes, with tests for exact round trips (missing, null and unknown fields included), a deck seen by two crawls, the same battle from both players' logs, a deck met twice in one crawl, two concurrent writers that both keep progressing, and a backup taken during writes. On all seven `league_timing_L*` raw files, imported into a temporary store, every observation reads back equal and the store averages at most 600 bytes per deck, indexes included.

**Implementer notes:** `clash_predictor/data/observations.py:build_observation` defines the observation; raw rows from before 18 December evening lack the player `name` and `clan` keys, and those before 20 December lack `log`. `collected_at` and `log` describe the sighting, not the battle, so they belong there. Any compression dictionary must live in the store with a version, because old rows need it forever. In the old states `seen` holds each 35-character ID twice (table and index); integer keys for tag and time avoid that, but tags that do not fit the encoding must still work. The store will reach about 100 million decks: putting time before player in the unique key keeps new entries close together on disk, and totals should be kept as counters, not `count(*)`. `sqlite3`'s stepwise backup starts over whenever another process commits, so copy in one step. Open the old states read-only.

### 2. All existing data is in the store

**Outcome:** Every raw observation file is imported as its own crawl with its original metadata, and the lists of fetched players are kept where they still exist. The old files are untouched.

**Steps:**
1. Write an importer that reads the raw files in `data/datasets/observations/` and `data/datasets/audit-20261216-000334/observations/`, commits in batches, resumes after an interruption, and does nothing on a second run.
2. Keep one crawl per collection run ID, named after its output. The six runs of each `leagues_L*` file are numbered in date order. `crawl_20261218` has two files from one run; import the 6,968,677-row one and check the smaller is contained in it.
3. Take each run's fetched players (`players.state = 'done'`, in `seq` order) from its old state. Each `leagues_L*` state holds only its latest run (match by run ID), so the other 35 league runs and the two audit runs have no list: record that it is missing. Import old crawls as finished: their queues and checkpoints are not carried over.
4. Import the newest run first. Where two runs share a deck, the kept copy is then the one with player names and clans. Compare the copies without `collected_at` and `log`, count the differences by field, and keep a few examples in a git-ignored report. Do not stop for them: the old files still exist, and the user sees the counts before anything is deleted.
5. Write a check that rebuilds each crawl's rows from the store and compares them with its raw file.
6. Test on `league_timing` in a temporary store, then run the full import and check detached.

**Verify:** The check passes for every raw file: the same number of rows, in the same order, each equal apart from the differences counted in step 4. Those differences touch nothing a training file uses (cards, evolution levels, tower, arena, mode, type). Report total decks, how many were duplicates between crawls, and the store's size (expected around 7 GB).

**Implementer notes:** There are 55 raw files in `observations/` with 14,436,755 rows, not counting the smaller `crawl_20261218` file, and 10,100 rows in the two audit files. The other `audit-*` folders hold output from automated tests: never import them. A 1-in-32 sample of IDs puts duplicates between crawls near 240,000. About 14,000 duplicates compared in full, all from crawls with the same fields, showed no differences, so expect only missing `name` and `clan`. `observations/.dataset-6kpzpvx_.tmp` is a leftover partial export: do not import it. `experiments/local/modes/*.jsonl.gz` are other-mode captures and stay out.

### 3. Training files are exports from the store

**Outcome:** One command writes a training file from the store, chosen by filters, by crawl, or both. The same export can be repeated later even though the store has grown.

**Steps:**
1. Add an export command that reuses the selection rules in `clash_predictor/data/population.py` and the projection in `observations.py` and `preparation.py` beside it. Keep the current training file format, so training, benchmarks and retrieval need no change.
2. Record in the metadata the filters, the crawls, the last deck and the last sighting included, the row checksum and the newest battle time in the file.
3. Allow repeating an export from a training file's own metadata.

**Verify:** `python -m pytest` passes. Exports of `ladder_20261217`, `ranked_20261217` and `leagues_L1` give the same `deck_rows_sha256` as the existing files. Adding decks and sightings to a test store, including new sightings of old decks, does not change a repeated export.

**Implementer notes:** Write test exports to new names, never over the existing training files. Row order affects the checksum, so per-crawl exports follow sighting order. `leagues_L*` files are six runs in sequence. Old files were projected with the catalogue snapshot named in their metadata; use that one when comparing. A mismatch is accepted only if every differing row is one of the differences counted during import; anything else is a bug to fix. Read in batches instead of one long transaction, which would keep a running crawl's WAL from being cleared.

### 4. Crawls write to the store

**Outcome:** `python collect.py` and `python exp.py collect` save straight to the store, skip what it already has, and no longer create a database, raw file or training file per crawl.

**Steps:**
1. Replace `Work` in `clash_predictor/data/collection_state.py` with the store. Each crawl gets a name, and `--resume NAME` continues it with its saved settings. As now, an OS-held lock stops two processes from running the same crawl.
2. Remove `--out`, `--extend`, `--replace` and `--dedupe`, along with the publish step and the baseline import. Finishing a crawl marks it finished and drops its leftover queue in small batches, keeping the fetched players.
3. `--target` counts newly saved decks. Report new decks and already known decks separately.
4. A log counts towards the 80-log dry limit only if it gives the crawl no new sighting. Known decks are not a reason to stop.
5. Add `--max-store-gb N`. At each commit, compare the store's size (`page_count` × `page_size`, 1 GB = 10^9 bytes) with N, and once it is passed, stop cleanly with its own status and exit code 0. The crawl stays unfinished, so `--resume` with a higher limit continues it.
6. With `--max-store-gb` and no `--target`, nothing else ends the crawl by itself. API and network failures are waited out and retried. When the players run out, it reads again those it fetched longest ago, whose logs hold new battles by then, and waits if all of them were read in the last few hours.
7. Move `crawl_leagues.py` onto the store: its per-league totals become queries over its own crawls.
8. Update the README's collection section and the tests that assume per-crawl files.
9. Run a short live crawl twice under two names, into the real store. The second should report known decks and save none of them again.

**Verify:** `python -m pytest` passes, including interrupt and resume, a crawl that meets only known decks, a deck found by two crawls, stopping at the size limit and resuming with a higher one, and an unlimited crawl that survives an API outage and an empty queue. The live check in step 9 behaves as described, with at most 600 bytes of growth per new deck. Replaying the same fake logs through the old code (from a `git worktree`, writing to a temporary folder) and the new code against a temporary copy of the full store, the new one handles at least 90% of the old one's decks/s.

**Implementer notes:** `clash_predictor/data/collection.py` is about 1,500 lines and `tests/test_collection.py` about 1,700; read `_start_run`, `_publish`, `CrawlProgress.consume` and `_keep_owner_decks` first. `_keep_owner_decks` skips known decks before checking the filters; a sighting needs the filters checked first. Keep the current behaviour of committing every 25 logs or every second, but not its open transaction: today one stays open from commit to commit, which would lock out a second crawl. Compression can take a quarter of a core at full speed, so keep it off the request threads. Today an outage ends a crawl within about a minute: failed players count as read and as dry logs, and because the dry count is saved, resuming ends at once as "exhausted". The size leaves out the WAL because a long read can inflate it for a while; empty it with a checkpoint when a crawl stops. The queue counts towards the size, so keep its rows small: the last big crawl found 3.2 million players from 375,000 logs. A crawl without a size limit that meets only known decks must still end through its time limit or an empty queue.

### 5. A test crawls its own data

**Outcome:** A test is defined by crawl settings and a size. Running it crawls, scores every given model on the same decks, and logs the result.

**Steps:**
1. Record the newest battle time of the source dataset in every new checkpoint. Use the whole file, validation and test folds included, since those also shaped the model. Retrieval pools have the same value from their export. For older artifacts, work it out from the dataset they name, or require it as an argument.
2. Add the Python API and an `exp.py` command, along the lines of `evaluate([candidate, baseline], FreshTest(modes=["ranked", "ladder"], size=50_000))`. It must accept retrieval and hybrid predictors as well as checkpoints.
3. The crawl is an ordinary one named for the test, limited to battles after the latest cutoff among everything being scored. Its decks stay in the store and can be trained on afterwards.
4. Score the crawl's sightings, including decks the store already had, and report how many those were. `size` is the number of decks to score, so it counts sightings here, unlike `--target`.
5. Require a baseline. Use the existing contexts and Mean Recall@H, with paired intervals clustered by player (`clash_predictor/experiments/comparison.py`). Report the overall result, over all scored decks as crawled, and each mode.
6. Append to a log file tracked by git: a line when the test starts (settings, models and their hashes, cutoff, what is being compared) and one when it ends, including failures. Aggregate numbers only.
7. If the crawl ends short of `size`, stop without scoring and say so. Resuming the test continues the same crawl.

**Verify:** `python -m pytest` passes with a fake API, including: decks at or before the cutoff are never scored, a missing cutoff is refused, a failed test is logged, and an interrupted test resumes. One live test of 5,000 decks compares two existing models end to end and appears in the log.

**Implementer notes:** `experiments/confirm_dec17.py` does most of the scoring already: contexts, several arms, paired intervals and the refusal to run from a dirty tree. That refusal must ignore the test log itself, or the start line would block resuming. The collector's start filter includes its bound, so a battle exactly at the cutoff would pass it. The test must work while another crawl writes to the store. The user chose a normal crawl on purpose: do not cap decks per player, because clustering by player already keeps repeats from creating false certainty. Scores from different crawls are not comparable, so never print an old test's score beside a new one as if they were. The fixed validation set stays the tool for everyday tuning.

### 6. Sealing and the old files are gone

**Outcome:** No code or doc refers to sealed windows as a live rule, study scripts read the store, and the old copies are deleted.

**Steps:**
1. Remove `experiments/seal.py`, `experiments/confirm_dec17.py` and their tests. Keep the committed result files. `experiments/league_study.py` also uses `seal.rows` and `seal.battle_time`, so move those.
2. Replace `docs/sealed_test.md` with a page on how tests work now. Keep the `dec17_late` results there as a past finding, and say that `leagues_dec21` was never scored and is now ordinary data. Fix the links from the README and other docs.
3. Point every reader of the old files at the store: `experiments/bot_study.py`, `experiments/mode_capture.py`, `experiments/own_opponents.py` and `experiments/mode_study.py`. Remove the sealed ranges from `bot_study.py` and `league_study.py` without changing the date windows that define their published results: `league_study.py` still ends its data at 21 December 00:00 UTC.
4. Back up the store to a new folder on E: with the backup command, and run the import check against the copy.
5. Rerun the import check on the store. List the exact files to delete with sizes: `data/datasets/.collection/*.sqlite3` and their locks, the raw files in `data/datasets/observations/`, and the `.tmp` leftover after looking inside it. Commit everything so far, then hand off as BLOCKED with the list, the differences counted during import and the backup's location. The training files (about 0.5 GB) stay, because study scripts and recorded results refer to them.
6. Once the user approves, delete exactly the listed files. Then remove the importer, its check and any other code that only read the old layout, `exp.py prepare` included if nothing else needs it.

**Verify:** `python -m pytest` passes. A search of code and docs finds no live sealing rule and no reader of `.collection` or `observations/`. The updated scripts run against the store. Report `data/` before and after; expect about 58 GB down to under 10 GB, not counting decks crawled since the import.

**Implementer notes:** Deleting needs the user's approval in their own words, even if every check passes. The general instruction to work autonomously is not that approval, and neither is a message from another agent. `mode_capture.py` shuffles the fetched players with a fixed seed, so their order matters. `own_opponents.py` leaves out rows read from the owner's own log; keep that.
