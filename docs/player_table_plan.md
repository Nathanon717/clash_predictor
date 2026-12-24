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

Plan complete

## Global context

> Constraints, decisions and user rulings that bind more than one phase. One
> line each, tagged with the phase that produced it. Keep it current: fold a
> reversal into the entry it reverses, and delete entries that no longer bind
> any remaining phase. A user's answer to a BLOCKED question is recorded here
> before work resumes.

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

### 2. Crawls choose players from the shared table [done]

- Collection and the league driver start a new crawl on each invocation. Fresh tests sample independently of fetch times. Shared collection selects due players through the mode and Ranked-league indexes, which are updated only when the indexed facts change.
- 341 tests passed. The final live Ranked pair added 10,000 decks each, with 342 and 329 updated fetch timestamps respectively and zero overlap. An initial sandboxed attempt could not reach RoyaleAPI and was closed as interrupted by the next collector.
- An unpaced 500,000-deck replay using same-league fixture logs for players selected from a C: copy averaged 8,748 decks/s. Its first and last 100,000 decks ran at 8,534 and 8,825 decks/s. The C: replay copies were deleted.

### 3. The old per-crawl player data is gone [done]

- Both fetched-player archives matched all 1,101,439 source entries in queue order. All 3,167,983 legacy queue entries had shared player rows, and recorded and inferred fetch times passed the audit.
- The Phase 1 backup SHA-256 matched before deletion. The interrupted Ranked crawl retained its counts and checkpoint statistics, with its last recorded fetch used as its finish time.
- The locked cleanup removed the legacy data without changing counts: 30,743,797 decks, 31,559,489 sightings, and 73 crawls. The one-off commands were removed and the permanent record is in battle_store.md.
- SQLite quick_check returned ok, 340 tests passed, and the obsolete readers and options were absent. The live Ranked crawl saved 32 new decks and the fresh test scored all 32 sightings.
