# One table of players, shared by every crawl

> Lines starting with `>` are protocol. Follow them, never edit them.
> This plan is deleted once complete. Nothing outside it (docs, code, comments)
> may name it, its phases or its sections, or otherwise stop making sense
> without it.

**Goal:** Keep one row per player ever seen, with their latest name and clan and when we last fetched their battle log. Crawls choose whom to fetch from it, so per-crawl player lists and `--resume` go away, and a player's tag can be looked up by name.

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

Next: Phase 2

## Global context

> Constraints, decisions and user rulings that bind more than one phase. One
> line each, tagged with the phase that produced it. Keep it current: fold a
> reversal into the entry it reverses, and delete entries that no longer bind
> any remaining phase. A user's answer to a BLOCKED question is recorded here
> before work resumes.

- [Planning] User ruling: one row per unique tag any crawl has ever observed, fetched or not. An empty last-fetched time means never fetched. This replaces the per-crawl queues, the per-crawl fetched lists and resuming.
- [Planning] User ruling: keep only the latest name and clan, with no history table. Older names remain inside the saved battles.
- [Planning] Each row holds: tag, name, clan tag and clan name, last seen time, last seen mode, last known Ranked league, last known Trophy Road trophies and arena, last fetched time, and whether fetching has a problem (a failure, or an invalid tag). "Last seen" is the time of the newest battle the player appears in, not when we read it.
- [Planning] Battles are read out of order, and the row must come out the same in any order, ties included. Name and clan, mode, league, trophies, and arena each come from the newest applicable battle that states them, and the row keeps the battle time each came from. Trophies come from that player's starting trophies and the arena comes from the battle, both only in Trophy Road.
- [Phase 1] User ruling: store each player's last known arena and trophies, so --arena and --trophies crawls choose players from the shared table like any other crawl. Players whose stored values do not match the filter are not chosen; players with none known come last.
- [Planning] Every participant in a fetched log gets a row, including those in 2v2 and other battles the collector does not save. Mode and league come only from the four modes it does save.
- [Planning] A missing clan in a battle that has the player's name means they are in no clan. Battles imported without names say nothing about name or clan and must not blank either.
- [Planning] A failed fetch never sets the last-fetched time. An empty log counts as fetched. Invalid tags are never fetched again, and tags in `EXCLUDED_TAGS` (`clash_predictor/config.py`) are never fetched at all, though they get a row. The last-fetched time is saved in the same transaction as that log's decks, so a crash can cost a repeat fetch but never a lost log.
- [Planning] Crawl records and sightings stay as they are: each deck still shows which crawls saw it, in what order and when. Decks are never changed.
- [Planning] One shared-table crawl runs at a time. A second is refused with a clear message. A fresh test may still run beside one, as now, so updates to a row must be safe from two writers.
- [Planning] Fresh model tests do not choose players by last-fetched time, because taking never-fetched players first would skew the sample. They do update the table.
- [Planning] The store is `data/datasets/battles.sqlite3` (15.8 GB, 30.7M decks on 24 December 2026), git-ignored. Automated tests use temporary stores and never open it.
- [Planning] The GitHub repo is public. Nothing committed (code, tests, docs, this plan, commit messages) may contain real player tags, names or clans, apart from the owner's tag already in the config. Invented ones are fine. Store copies, logs and query output go in `data/raw/` or `.test-tmp/`, which are ignored. Other new files in `data/datasets/` are not.
- [Planning] Commands expected to take over 15 minutes go to the user (`AGENTS.md`): stop as BLOCKED with the exact command. Time a sample first. Done as written, nothing here should need that. C: is a fast SSD with 114 GB free, and `quick_check` takes about 5 minutes there. E: is a hard disk: a full copy takes about 3 minutes, but `quick_check` could take over an hour, so never run it there.
- [Planning] No crawl is running. `ranked_20261224` was stopped cleanly at the user's request. Do not start a long crawl as part of this plan.
- [Planning] Out of scope: the seed pool file (`data/raw/seed_pool.json`), which still supplies starting players for fresh tests and when the table has none that suit, including for arena and trophy crawls.
- [Phase 1] The verified pre-migration backup is `E:/Backups and Storage/clash-battle-store-player-table-20261224/battles.sqlite3`. SHA-256 `258E335D51AF8F1B7AD44168BCAA5ADCC055BBEF2D07A868FA534393E40EDDF1` matched the checked C: snapshot. Keep this copy for the later cleanup.

## Phases

> Tag a phase `[in progress]` when you start it, `[done]` when its Verify
> passes. Untagged means untouched.
> Work until the current phase is done, then stop; do not start the next one.
> REMEMBER!! If most of your context is no longer relevant to the rest of the
> phase and much of the phase remains, load the `handoff-check` skill and follow it.
> Verify passes: load the `phase-done` skill.
> A future phase that turns out wrong is edited only with the user's approval.

### 1. Every known player is in one table, and can be found by name [done]

- `clash_predictor/data/players.py` and `battle_store.py` add the shared table and Unicode name lookup. The collector and fresh tests update it in the crawl transaction.
- Trophy Road trophies and arena are independent, dated facts. The backfill uses each player's own starting trophies and the arena shared by both players. Older in-progress backfills resume with a Trophy Road replay.
- `player_backfill.py` and `player_backfill_check.py` migrated and independently verified 4,517,569 players, 1,230,746 with Trophy Road trophies and arena. The 1,000-row sample included both values and their source times. Every completed crawl entry had a fetch time. Lookup took 0.000764 s, the second backfill made zero changes, and 340 tests passed.
- Both C: trial copies were removed after use. The original C: snapshot passed `quick_check` with 30,703,797 decks and 31,511,405 sightings before the verified E: copy was made.

### 2. Crawls choose players from the shared table

**Outcome:** A crawl picks never-fetched players first, then those fetched longest ago. Stopping is final, and running the same command again carries on naturally.

**Steps:**
1. Replace the per-crawl queue with selection from `players`. Choose players whose last seen mode, league, arena and trophies suit the crawl, never-fetched first, then fetched longest ago. Players with no known mode come last. Keep the current rotation that stops crowded leagues starving sparse ones. Never refetch anyone fetched within the last 4 hours (the current limit), including players from the seed pool and leaderboards. New crawls stop writing `crawl_players`, but its rows and the saved checkpoints stay untouched until Phase 3.
2. Keep only short-lived state in memory: players being fetched, players fetched but not yet saved, and players whose fetch failed during this crawl. Failed players may be tried again later, without blocking the queue or looping on one player.
3. When no suitable player is due, a crawl with a target ends as exhausted, and an unlimited one waits. Both still use seeds and leaderboards when the table has nobody suitable. The stop after 80 dry logs and the reseeding on dry logs stay. A `--leaderboard` crawl still fetches only the listed players, and no longer saves their tags in the crawl record.
4. Remove `--resume`, saved crawl settings checks and checkpoints from both collection commands. A `--name` already used gets a number added, so the same command can be run again. Ctrl+C, timeouts, API failure and the size limit all save finished logs and close the crawl record with its reason and full totals (an interrupt now saves only a few counts). A killed crawl cannot do that, so the next crawl to take the lock closes its record as interrupted. It leaves alone fresh tests, which may be running, and `ranked_20261224`, which Phase 3 closes. An unlimited crawl still waits out API outages.
5. Hold one lock for the whole store so only one shared-table crawl runs.
6. Give fresh tests a private temporary queue that starts empty and is filled the way it is today. Remove their `--resume`: an interrupted test is run again under a new name, and the journal still records the interruption.
7. Make `crawl_leagues.py` start a new crawl for the decks still missing, instead of resuming. Retrying through an outage or a dry league must not pile up empty crawl records.
8. Update `README.md`, `docs/battle_store.md`, `docs/fresh_test.md` and any other doc or help text about resuming a crawl. `docs/developer_experience_and_integration.md` links to the README heading "Collect and resume a crawl". Tell the user that their local `data/raw/ranked_20261224_resume.cmd` no longer works.

**Verify:** `python -m pytest` passes, with tests for: never-fetched before oldest-fetched; the 4-hour limit; a crawl killed mid-way whose successor neither loses a log nor refetches committed players, and closes its record; an outage that starts with a large queue; a sparse league keeping its share; a refused second crawl; excluded tags never fetched; a fresh test ignoring last-fetched times; and an arena crawl and a trophy-range crawl choosing matching players. A test also checks that the player lookups use their index. Live: two Ranked crawls of 10,000 new decks, the second fetching none of the first's players (compare last-fetched times). On a C: copy of the full store with its filled table, an unpaced replay of at least 500,000 new decks, for players the table chooses, sustains at least 5,000 decks/s and is no slower at the end than at the start. Delete the copy.

**Implementer notes:** Read `Frontier`, `CrawlProgress`, `_crawl` and `_crawl_named` in `data/collection.py`, `CrawlState` in `data/collection_state.py`, and `_run` in `experiments/fresh_test.py`. SQLite once ignored the queue index and scanned 2M players for each pick, which cut a crawl from 1,950 to 430 decks/s and never showed on small stores. Check speed at full size. Progress lines and final totals must not count the table either. SQLite sorts empty values first, so one index on mode, league and last-fetched time can serve both groups. Changing last seen time must not rewrite that index. The Ranked API limit is about 72 requests/s for a minute before it answers 429.

### 3. The old per-crawl player data is gone

**Outcome:** `crawl_players` and crawl checkpoints no longer exist, and nothing reads them.

**Steps:**
1. Save each crawl's exact fetched-player list, in its original order and with fetched times, to one compressed, git-ignored file in `data/raw/`. Copy it beside the new backup, and check that it reads back equal to `crawl_players`. `experiments/bot_study.py` and `experiments/mode_capture.py` need these lists to be reproduced, and `mode_capture.py` samples by position, so make them read the file.
2. Confirm every tag in `crawl_players` is in `players`, and that a player fetched in any crawl has a last-fetched time, no earlier than that crawl's.
3. Mark `ranked_20261224` as closed, keeping its counts. Its requests, player outcomes, population coverage and running time exist only in its checkpoint, so write them into its record first.
4. Drop `crawl_players` and the checkpoint column with a one-off command that holds the store's lock, and remove their code. Opening a store must never drop anything. Approval of this plan covers this deletion once steps 1 and 2 pass and the Phase 1 backup is verified. If any check fails, stop as BLOCKED.
5. Remove the one-off commands, and record the lasting facts in `docs/battle_store.md`.

**Verify:** `python -m pytest` passes. `quick_check` is ok, and deck, sighting and crawl counts are unchanged from before the drop. A search finds no reader of the removed table, column or options. A short live Ranked crawl and a small fresh test both complete. Commit the code before the fresh test, which refuses uncommitted changes, then commit the lines it adds to `experiments/fresh_tests.jsonl`.

**Implementer notes:** Dropping the table leaves about 235 MB of free space inside the file for later crawls to reuse. Do not compact the file: it needs a second full-size copy for little gain.
