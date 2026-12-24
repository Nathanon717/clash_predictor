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

Next: Phase 1

## Global context

> Constraints, decisions and user rulings that bind more than one phase. One
> line each, tagged with the phase that produced it. Keep it current: fold a
> reversal into the entry it reverses, and delete entries that no longer bind
> any remaining phase. A user's answer to a BLOCKED question is recorded here
> before work resumes.

- [Planning] User ruling: one row per unique tag any crawl has ever observed, fetched or not. An empty last-fetched time means never fetched. This replaces the per-crawl queues, the per-crawl fetched lists and resuming.
- [Planning] User ruling: keep only the latest name and clan, with no history table. Older names remain inside the saved battles.
- [Planning] Each row holds: tag, name, clan tag and clan name, last seen time, last seen mode, last known Ranked league, last fetched time, and whether fetching has a problem (a failure, or an invalid tag). "Last seen" is the time of the newest battle the player appears in, not when we read it. The league is kept when a player's newest battle is Trophy Road.
- [Planning] Battles are read out of order, and the row must come out the same in any order, ties included. So name and clan, mode, and league each come from the newest battle that states them, and the row also keeps the battle time each came from.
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
- [Planning] Out of scope: the seed pool file (`data/raw/seed_pool.json`), which still supplies starting players when the table has none that suit, and for fresh tests and arena or trophy filters.

## Phases

> Tag a phase `[in progress]` when you start it, `[done]` when its Verify
> passes. Untagged means untouched.
> Work until the current phase is done, then stop; do not start the next one.
> REMEMBER!! If most of your context is no longer relevant to the rest of the
> phase and much of the phase remains, load the `handoff-check` skill and follow it.
> Verify passes: load the `phase-done` skill.
> A future phase that turns out wrong is edited only with the user's approval.

### 1. Every known player is in one table, and can be found by name

**Outcome:** The store has a `players` table filled from all existing data. The collector keeps it current, and one command turns a player name into matching tags. Crawls still choose players the old way, and resuming still works.

**Steps:**
1. Make a new store backup. Run the store's backup command to a file on C:, check it there (SQLite `quick_check`, deck and sighting counts equal to the live store), then copy it to a new folder on E: and compare SHA-256. It needs about 16 GB on each. Leave the older backup in `E:/Backups and Storage/clash-battle-store-20261224/` alone.
2. Add the table, with a unique tag and an index on name. Existing stores gain it when opened for writing. Do not raise the store's schema version: older stores and the backups must still open read-only.
3. Update it from every battle in every fetched log, for every participant, including battles whose decks are already saved or that fail the crawl's filters. Record fetch results. Fresh tests update it too.
4. Backfill it with a resumable one-off command, tried on the C: copy before the live store. Delete the copy afterwards.
   - names, clans, last seen time, mode and league from both sides of every saved deck
   - last-fetched times from `crawl_players.fetched_at` and from the `collected_at` of sightings, for the player whose log it was, keeping the latest
   - every player in `crawl_players`, including those no deck mentions, and its `failed` rows as a fetch problem
   - tags in `data/raw/legacy_queued_players_20261224.tsv.gz`
   - the league in those last two sources, only for players with no league from a battle, since it has no date
5. Add a lookup command that takes a name and lists every match, most recently seen first, with tag, clan, last seen time, mode and league. Ignore letter case in every alphabet (SQLite's own `NOCASE` covers only A-Z), and print any script on a Windows console or to a file. Names are not unique, so never pick one silently.

**Verify:** `python -m pytest` passes, with tests for: the same battles in any order giving the same row; an older battle read later not overwriting a newer name, clan or mode, but filling in a name that only it has; leaving a clan; a nameless import not blanking a name; a failed fetch; an invalid tag; two players sharing a name; and lookup of a non-English name in another case. On the real store, straight after the backfill, one separate pass over the decks and the other sources confirms that the number of players equals the distinct tags, and that a random sample of 1,000 players matches their battles. (No index finds a player's battles, so do not search per player.) Every `done` player in `crawl_players` has a last-fetched time, a second backfill changes nothing, and a name lookup takes under 0.1 s. Report the table's size.

**Implementer notes:** About 4.1M distinct players are in decks and `crawl_players`, before opponents without their own deck and the saved tags file. One process reads about 23,000 decks/s (22 minutes for all), so split the backfill and the checking pass by deck ID across a few processes that only read, with one writer. The PC has 16 GB of memory. The league is the battle's own (`battle_league`), the same for both players: `owner_league` is empty in a 20,000-deck sample. In `crawl_players`, rows from imported crawls have `state = 'done'` and no `fetched_at`: they were fetched, not queued. Use their sightings for the time, or the crawl's finish time if they have none. 37 imported crawls have no rows there at all, so their sightings are the only record of who was fetched. Imported sightings have no `log.side`, and there the log owner is the opponent in the row. In newer rows `side` says whose log it was. The six oldest crawls have no names: `arena-pit-live`, `broad-live`, `broad_20261216`, `ladder_20261217`, `ranked_20261217` and `crawl_20261218`.

### 2. Crawls choose players from the shared table

**Outcome:** A crawl picks never-fetched players first, then those fetched longest ago. Stopping is final, and running the same command again carries on naturally.

**Steps:**
1. Replace the per-crawl queue with selection from `players`. Choose players whose last seen mode and league suit the crawl, never-fetched first, then fetched longest ago. Players with no known mode come last. Keep the current rotation that stops crowded leagues starving sparse ones. Never refetch anyone fetched within the last 4 hours (the current limit), including players from the seed pool and leaderboards. New crawls stop writing `crawl_players`, but its rows and the saved checkpoints stay untouched until Phase 3.
2. Keep only short-lived state in memory: players being fetched, players fetched but not yet saved, and players whose fetch failed during this crawl. Failed players may be tried again later, without blocking the queue or looping on one player.
3. When no suitable player is due, a crawl with a target ends as exhausted, and an unlimited one waits. Both still use seeds and leaderboards when the table has nobody suitable. The stop after 80 dry logs and the reseeding on dry logs stay. A `--leaderboard` crawl still fetches only the listed players, and no longer saves their tags in the crawl record.
4. Remove `--resume`, saved crawl settings checks and checkpoints from both collection commands. A `--name` already used gets a number added, so the same command can be run again. Ctrl+C, timeouts, API failure and the size limit all save finished logs and close the crawl record with its reason and full totals (an interrupt now saves only a few counts). A killed crawl cannot do that, so the next crawl to take the lock closes its record as interrupted. It leaves alone fresh tests, which may be running, and `ranked_20261224`, which Phase 3 closes. An unlimited crawl still waits out API outages.
5. Hold one lock for the whole store so only one shared-table crawl runs.
6. Give fresh tests a private temporary queue that starts empty and is filled the way it is today. Remove their `--resume`: an interrupted test is run again under a new name, and the journal still records the interruption.
7. Make `crawl_leagues.py` start a new crawl for the decks still missing, instead of resuming. Retrying through an outage or a dry league must not pile up empty crawl records.
8. Update `README.md`, `docs/battle_store.md`, `docs/fresh_test.md` and any other doc or help text about resuming a crawl. `docs/developer_experience_and_integration.md` links to the README heading "Collect and resume a crawl". Tell the user that their local `data/raw/ranked_20261224_resume.cmd` no longer works.

**Verify:** `python -m pytest` passes, with tests for: never-fetched before oldest-fetched; the 4-hour limit; a crawl killed mid-way whose successor neither loses a log nor refetches committed players, and closes its record; an outage that starts with a large queue; a sparse league keeping its share; a refused second crawl; excluded tags never fetched; and a fresh test ignoring last-fetched times. A test also checks that the player lookups use their index. Live: two Ranked crawls of 10,000 new decks, the second fetching none of the first's players (compare last-fetched times). On a C: copy of the full store with its filled table, an unpaced replay of at least 500,000 new decks, for players the table chooses, sustains at least 5,000 decks/s and is no slower at the end than at the start. Delete the copy.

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
