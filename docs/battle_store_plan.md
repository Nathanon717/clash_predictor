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
- [Planning] The stored unit is one player's deck in one battle, identified by the existing `#TAG_<battleTime>` ID. A battle can therefore have two rows, one per player.
- [Planning] Skipping a known deck still records a sighting: which crawl saw it, in what order, when, and the `log` details. Without this, a crawl's data would be skewed towards whatever earlier crawls missed. Players found in known battles are still queued.
- [Planning] User ruling: nothing is sealed. A model is tested on a normal crawl made when the test runs, limited to battles newer than the data the model was built from. No vault of held-out players, no date line, no ID lists, no one-deck-per-player rule: all were considered and rejected as harder to think about or unnecessary.
- [Planning] The store is `data/datasets/battles.sqlite3`, git-ignored. Nothing committed to the repo may contain player tags.
- [Planning] Storage must be lossless: a stored deck reads back as the same observation JSON. Python 3.10 is supported, so compression is limited to the standard library (zlib, lzma), not zstd.
- [Planning] Sizes measured on 22 December 2026: 55 GB in `data/`, of which 53 GB is `.collection/*.sqlite3` at about 4.7 KB per deck. Payloads average 3,840 bytes of JSON and shrink to 350-385 with zlib level 6 and a 32 KB shared dictionary, at about 11,000 rows/s on one core. The crawl saves about 2,500 decks/s.
- [Planning] C: had 93 GB free. Old files are deleted only in the last phase, after verification and the user's explicit approval.
- [Planning] No crawls with the old collector once the import has run, until the crawler writes to the store. The importer can be rerun if one happens anyway.
- [Planning] Commands expected to take over 15 minutes are given to the user to run, so they must be resumable.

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
1. Design the schema around four things: decks (unique per player and battle time), sightings, crawls (name, settings, filters, dates, stats, status), and per-crawl working state (player queue, checkpoint). The fields that exports filter on (battle time, mode, battle type, league, arena, trophies) are real columns.
2. Move static card details (name, icon URLs, rarity, elixir, maximum levels) into a table stored once per distinct version, if measurement shows it beats dictionary compression alone. Compare both on real rows and keep the simpler one unless the gain is clear.
3. Adding a deck is one operation that saves it if new, records the sighting either way, and says which happened.
4. Let two crawls and a reader use the store at once (WAL, a busy timeout, short write transactions).
5. Add a backup command that makes a consistent copy to a given path while the store is in use.

**Verify:** `python -m pytest` passes, with tests for exact round trips (missing, null and unknown fields included), a deck seen by two crawls, the same battle from both players' logs, and two concurrent writers. On all seven `league_timing_L*` raw files, every observation reads back equal and the store averages at most 600 bytes per deck, indexes included.

**Implementer notes:** `data/observations.py:build_observation` defines the observation; older raw rows lack `log`, `clan` and player names. `collected_at` and `log` describe the sighting, not the battle, so they belong there. Any compression dictionary must live in the store with a version, because old rows need it forever. In the old states `seen` holds each 35-character ID twice (table and index); integer keys for tag and time avoid that, but tags that do not fit the encoding must still work. Open the real states read-only.

### 2. All existing data is in the store

**Outcome:** Every raw observation file is imported as its own crawl with its original metadata, and the lists of fetched players are kept. The old files are untouched.

**Steps:**
1. Write an importer that reads the raw files in `data/datasets/observations/` and any under `data/datasets/audit-*`, commits in batches, resumes after an interruption, and does nothing on a second run.
2. Keep one crawl per collection run ID. `crawl_20261218` has two files from one run; import the 6,968,677-row one and check the smaller is contained in it.
3. Take each run's fetched players (`players.state = 'done'`) from its old state. Import old crawls as finished: their queues and checkpoints are not carried over.
4. When two files hold the same deck, compare them without `collected_at` and `log`. Count the differences by field. If anything other than card or profile details differs, stop and show the user.
5. Write a check that rebuilds each crawl's rows from the store and compares them with its raw file.
6. Test on `league_timing`, then give the user the full import and check commands.

**Verify:** The check passes for every raw file: the same number of rows, in the same order, each equal apart from the differences counted in step 4. Report total decks, how many were duplicates between crawls, and the store's size (expected around 7 GB or less).

**Implementer notes:** There are about 14.4M rows before removing duplicates, so expect a run well over 15 minutes. All old states had the same row counts as their published raw files on 22 December 2026. `observations/.dataset-6kpzpvx_.tmp` is a leftover partial export: do not import it. `experiments/local/modes/*.jsonl.gz` are other-mode captures and stay out.

### 3. Training files are exports from the store

**Outcome:** One command writes a training file from the store, chosen by filters, by crawl, or both. The same export can be repeated later even though the store has grown.

**Steps:**
1. Add an export command that reuses the selection rules in `data/population.py` and the projection in `data/observations.py` and `data/preparation.py`. Keep the current training file format, so training, benchmarks and retrieval need no change.
2. Record in the metadata the filters, the crawls, the last store row included, the row checksum and the newest battle time in the file.
3. Allow repeating an export from a training file's own metadata.

**Verify:** `python -m pytest` passes. Exports of `ladder_20261217`, `ranked_20261217` and `leagues_L1` give the same `deck_rows_sha256` as the existing files. Adding decks to a test store does not change a repeated export.

**Implementer notes:** Row order affects the checksum, so per-crawl exports follow sighting order. `leagues_L*` files are six runs in sequence. Old files were projected with the catalogue snapshot named in their metadata; use that one when comparing. If a mismatch comes only from differences counted during import, list the rows and ask the user whether to accept it.

### 4. Crawls write to the store

**Outcome:** `python collect.py` and `python exp.py collect` save straight to the store, skip what it already has, and no longer create a database, raw file or training file per crawl.

**Steps:**
1. Replace `Work` in `data/collection_state.py` with the store. Each crawl gets a name, and `--resume NAME` continues it with its saved settings.
2. Remove `--extend`, `--replace` and `--dedupe`, along with the publish step and the baseline import. Finishing a crawl marks it finished and drops its leftover queue, keeping the fetched players.
3. `--target` counts newly saved decks. Report new decks and already known decks separately.
4. Move `crawl_leagues.py` onto the store: its per-league totals become queries.
5. Update the README's collection section and the tests that assume per-crawl files.
6. Run a short live crawl twice under two names. The second should report known decks and save none of them again.

**Verify:** `python -m pytest` passes, including interrupt and resume, a crawl that meets only known decks, and a deck found by two crawls. The live check in step 6 behaves as described, at no less than 90% of the old collector's decks/s and at most 600 bytes of growth per new deck.

**Implementer notes:** `data/collection.py` is about 1,500 lines and `tests/test_collection.py` about 1,700; read `_start_run`, `_publish`, `CrawlProgress.consume` and `_keep_owner_decks` first. Keep the current behaviour of committing every 25 logs or every second. Compression can take a quarter of a core at full speed, so keep it off the request threads. A crawl that meets only known decks must still end through its time limit or an empty queue.

### 5. A test crawls its own data

**Outcome:** A test is defined by crawl settings and a size. Running it crawls, scores every given model on the same decks, and logs the result.

**Steps:**
1. Record the newest battle time of the source dataset in every new checkpoint. Use the whole file, validation and test folds included, since those also shaped the model. Retrieval pools have the same value from their export. For older artifacts, work it out from the dataset they name, or require it as an argument.
2. Add the Python API and an `exp.py` command, along the lines of `evaluate([candidate, baseline], FreshTest(modes=["ranked", "ladder"], size=50_000))`. It must accept retrieval and hybrid predictors as well as checkpoints.
3. The crawl is an ordinary one named for the test, with its start date set to the latest cutoff among everything being scored. Its decks stay in the store and can be trained on afterwards.
4. Score the crawl's sightings, including decks the store already had, and report how many those were. `size` is the number of decks to score, so it counts sightings here, unlike `--target`.
5. Require a baseline. Use the existing contexts and Mean Recall@H, with paired intervals clustered by player (`experiments/comparison.py`). Report the overall result and each mode.
6. Append to a committed log: a line when the test starts (settings, models and their hashes, cutoff, what is being compared) and one when it ends, including failures. Aggregate numbers only.
7. If the crawl ends short of `size`, stop without scoring and say so. Resuming the test continues the same crawl.

**Verify:** `python -m pytest` passes with a fake API, including: decks at or before the cutoff are never scored, a missing cutoff is refused, a failed test is logged, and an interrupted test resumes. One live test of 5,000 decks compares two existing models end to end and appears in the log.

**Implementer notes:** `experiments/confirm_dec17.py` does most of the scoring already: contexts, several arms, paired intervals and the refusal to run from a dirty tree. The user chose a normal crawl on purpose: do not cap decks per player, because clustering by player already keeps repeats from creating false certainty. Scores from different crawls are not comparable, so never print an old test's score beside a new one as if they were. The fixed validation set stays the tool for everyday tuning.

### 6. Sealing and the old files are gone

**Outcome:** No code or doc refers to sealed windows as a live rule, study scripts read the store, and the old copies are deleted.

**Steps:**
1. Remove `experiments/seal.py`, `experiments/confirm_dec17.py` and their tests. Keep the committed result files.
2. Replace `docs/sealed_test.md` with a page on how tests work now. Keep the `dec17_late` results there as a past finding, and say that `leagues_dec21` was never scored and is now ordinary data. Fix the links from other docs.
3. Point `experiments/bot_study.py` and `experiments/mode_capture.py` at the store. Remove the sealed ranges from `bot_study.py` and `league_study.py` without changing the date windows that define their published results.
4. Have the user make a backup of the store, ideally on another drive, and run its check.
5. Rerun the import check, then list the exact files to delete with sizes: `.collection/*.sqlite3` and their locks, the raw files in `observations/`, and the `.tmp` leftover after looking inside it. Ask for approval, then delete. The training files (about 0.5 GB) stay, because study scripts and recorded results refer to them.
6. Remove the importer and any code that only read the old layout.

**Verify:** `python -m pytest` passes. A search of code and docs finds no live sealing rule and no reader of `.collection` or `observations/`. The updated scripts run against the store. Report `data/` before and after; expect about 55 GB down to under 10 GB.

**Implementer notes:** Deleting needs the user's approval even if every check passes: hand off as BLOCKED with the list.
