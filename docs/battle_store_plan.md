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

Phase 6 in progress, steps 4?5. The handoff count called for a fresh session. The study changes and sharded checker are committed, and all 327 pytest tests passed in three disjoint groups. Mode-capture player order, the bot extract and the owner's retrieval pool passed their store smoke checks. The mode and league study checks are in the detached smoke job. The documented broad audit replay matched its published deck-row hash. No data has been deleted and the Ranked crawl has not started.

The backup is `E:/Backups and Storage/clash-battle-store-20261224/battles.sqlite3` (7,207,931,904 bytes). Detached PID 4340 verifies both databases, backup first, with three read-only shards each. See `.test-tmp/cleanup/import-checks.log` and the shard logs and reports alongside it. If interrupted, resume from the repo root with `python -u -c "import runpy; runpy.run_path('.test-tmp/cleanup/import_checks.py')"`. The supervisor validates complete coverage and writes `backup-combined.json` and `live-combined.json`. Detached study PID 29880 logs to `.test-tmp/cleanup/study-checks.log`.

The exact 94 deletion candidates and byte sizes are in `.test-tmp/cleanup/delete-inventory.tsv` (SHA-256 `393a2fbebc66b24e075b0ef35542c59ff2af24b7e7581af0ce3615fd31226ffc`). They total 57,652,694,759 bytes. The temporary gzip is a truncated copy of the broad crawl with 1,294,029 matching complete rows. The pre-cleanup inventory measured 65,435,312,289 bytes before the local audit replay export. The prior import recorded 8,432 differing rows, each differing on the two participants' names and clans, with zero training-field differences.

Wait for the detached checks, then record their totals and stop at step 5 as BLOCKED for explicit deletion approval. Include the inventory and backup location in that handoff and state that a Ranked crawl may be writing to the store when step 6 resumes. The orchestrator owns starting that crawl after the BLOCKED handoff.

```load
run git status --short
run tail -n 12 .test-tmp/cleanup/import-checks.log .test-tmp/cleanup/study-checks.log
```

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

- [Phase 1] Unscoped store reads return immutable deck data. Reconstruct a crawl through its first sightings in sequence to recover its original `collected_at` and `log` fields.

- [Phase 2] Keep the legacy raw files and states until the approved cleanup. The import verification report, including difference counts and examples needed before deletion, is git-ignored at `data/datasets/battles.sqlite3.legacy-check.json`.

- [Phase 3] Training exports carry `newest_battle_time` for the latest row actually emitted, or null when none has a timestamp.

- [Phase 4] Orchestrator decision, under the user's autonomy ruling: short live verification crawls into the real store that a phase's steps call for need no further approval. The long Ranked crawl is still the orchestrator's to start.
- [Phase 4] Orchestrator decision: the paced replay (99.2%) shows only that the collector keeps up with the API, not that the 90% check passed. The unpaced result (45% of the old speed, before log sharing) must be measured again on the final code and reported as it is. Profile it once and take cheap wins, such as SQLite cache size. The phase may close below 90% unpaced if the collector sustains at least twice the live rate (5,000 decks/s) on a full-store copy, with the shortfall recorded for the user.
- [Phase 4] Orchestrator decision: the unlimited crawl must survive a long outage that starts with a large queue. A test must show the queue is not worked through as failures while the API is down, and that crawling resumes with those players once it returns.

## Phases

> Tag a phase `[in progress]` when you start it, `[done]` when its Verify
> passes. Untagged means untouched.
> Work until the current phase is done, then stop; do not start the next one.
> REMEMBER!! If most of your context is no longer relevant to the rest of the
> phase and much of the phase remains, load the `handoff-check` skill and follow it.
> Verify passes: load the `phase-done` skill.
> A future phase that turns out wrong is edited only with the user's approval.

### 1. A store module saves and returns decks compactly [done]

- `clash_predictor/data/battle_store.py` provides `BattleStore` and `python -m clash_predictor.data.battle_store backup DESTINATION`. The collector and existing data have yet to be migrated.
- A 3,500-row sample favored versioned card details plus a compression dictionary (173 versus 596 compressed payload bytes per deck). The full seven-file check read back 70,000 exact observations, at 567.06 bytes per deck including indexes. The suite passed 332 tests.
- A competing journal-mode change can bypass SQLite's busy handler during first open. The store retries this startup race within the configured timeout.

### 2. All existing data is in the store [done]

- `python -m clash_predictor.data.battle_import` provides resumable `import` and `check` commands. The check verified 57 raw files across 56 crawls, including the smaller `crawl_20261218` export as a subset. The old raw files and states were preserved.
- The store contains 14,206,576 decks and uses 7,175,036,928 bytes. The import recorded 240,279 duplicate decks across crawls and 37 crawls with missing fetched-player lists.
- The check found 8,432 differing rows. Each of `player.name`, `player.clan`, `opponent.name`, and `opponent.clan` differed on 8,432 rows. Zero differences affected training fields.
- The 70,000-row `league_timing` check matched every row and fetched-player list. Repeating the import left the temporary database byte-for-byte identical. An interruption during duplicate comparison rolled back its batch and resumed from the last committed sighting. The full pytest suite passed.

### 3. Training files are exports from the store [done]

- `exp.py export` in `clash_predictor/data/battle_export.py` pins the deck and sighting limits. Crawl arguments are processed in order and each deck uses its first sighting across them. Replay checks the source and training row digests before publishing.
- The full suite passed 334 tests. The ladder, Ranked and six-run League 1 exports matched all three legacy training checksums exactly using their recorded catalogue snapshot. Scoped and unscoped replay matched after adding new decks and sightings of existing decks.

### 4. Crawls write to the store [done]

- Both collection entry points write named, resumable crawls directly to the shared store. The league driver reads imported and new crawl totals there.
- The suite passed 322 tests. Both entry points preserved all 500 queued players during 12 simulated one-minute API outage waits and resumed fetching after recovery. Empty-frontier recycling and size-limit resume also passed.
- Two final live crawls read the same 240 players. The first saved 9,848 decks and saw 1,094 known decks. The second saw 10,942 known decks, all overlapping the first crawl, with zero new decks.
- Sharing the fetched log metadata across both perspectives and discarding finished checkpoints brought pair growth down from 603 to 604 bytes in earlier live samples to 585.2 bytes per new deck. The final first crawl alone used 534.0 bytes per new deck.
- On a temporary full-store copy the final paced replay (50,000 decks, eight workers, 125 ms per request) ran at 3,110 decks/s versus 3,159 (98.5%). The final unpaced replay (100,000 decks) ran at 6,586 versus 8,764 (75.1%). It missed 90% and met the approved 5,000 decks/s threshold.
- The profile led to reuse of compressed sighting metadata and parsed battle timestamps. One 32 MiB SQLite cache trial reached 6,924 decks/s. The reported final results use the default cache.
- Temporary store copies and the replay worktree were removed. The indefinite Ranked crawl remains for the orchestrator after the plan is complete.

### 5. A test crawls its own data [done]

- `exp.py fresh-test` and `clash_predictor/experiments/fresh_test.py` compare checkpoints, retrieval pools and hybrids on the same sightings with paired player-clustered intervals. New checkpoint cutoffs cover the whole source corpus.
- All 331 tests passed in three disjoint pytest groups. The fake API verified strict cutoff exclusion, missing-cutoff failure logging, known-deck sightings and resume after interruption, API failure and exhaustion.
- The live test used seed-11 Baseline v1 and the mode-aware embedding MLP selected at learning rate 0.003. Both checkpoint metadata files matched each other and the reconstructed training and validation fingerprints. The whole source pool, including held-out folds, set their legacy cutoff to 2026-12-17 12:35:05.973 UTC.
- The sandboxed attempt timed out with zero sightings. The same crawl resumed with network access and a cached catalogue, scoring all 5,000 decks (4,748 Ranked, 252 Trophy Road, 121 previously known). Mean Recall@H rose by 1.01 percentage points overall (paired 95% CI +0.72 to +1.29). Start, timeout, resume and completion are in `experiments/fresh_tests.jsonl`.

### 6. Sealing and the old files are gone [in progress]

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
