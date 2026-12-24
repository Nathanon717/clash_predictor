# Battle store operations

The collector and fresh tests share `data/datasets/battles.sqlite3`. Each
`#TAG_<battleTime>` identifies one player's deck, so a battle may have two
stored perspectives. The first saved observation is immutable. A crawl records
its first eligible sighting of each deck, including its sequence and collection
log, even when another crawl already saved the deck. The `players` table
maintains one row per known player, including participants in logs whose
decks were filtered out. Each row tracks the player's latest known name,
clan, mode, Ranked league, Trophy Road arena and trophies, and the last
successful log fetch. An empty log counts as a successful fetch.

Last seen means the newest battle the player appears in. Profile and selection
fields each retain their own source time and use the newest applicable value,
with deterministic ties for out-of-order imports. A named participant with no
clan clears the previous clan. Observations without a name leave both fields
alone. Trophy Road trophies come from the participant's starting trophies,
and arena comes from that battle. Both fields can be used to select players
for a crawl. A failed request leaves the last successful fetch time intact.

Each SQLite connection belongs to one thread. Use a read-only connection for
study scripts and read the live store in short batches. The collector can
write while those scripts read. Use the store's backup command for a
consistent copy of an active database.

```powershell
python -m clash_predictor.data.battle_store backup DESTINATION
```

The lossless codec uses versioned card details and a stored zlib dictionary.
Check observation equality with `canonical_source_line` since Python's numeric
equality can hide differences in the recorded JSON. Tests use temporary stores.

## Long-running collection

Start a new crawl with the population and size limit you want.

```powershell
python collect.py --name ranked --mode ranked --max-store-gb 50
```

The limit is 50 decimal GB for the main database file. The `-wal` and `-shm`
sidecars are excluded because a long read can inflate the WAL. One collector
owns the store-wide lock at a time. Fresh tests use their own candidate list
and can write to the same store. SQLite commits each batch of sightings and
player updates together. A killed process leaves an unfinished crawl
record, which the next collector closes. Collection with a size limit and
no target waits through outages and between eligible fetches.

## December 2026 migration

On December 24 the legacy import was checked for all 56 crawls on the live
store and on the backup at
`E:/Backups and Storage/clash-battle-store-20261224/battles.sqlite3`. The
8,432 differing rows differed only in participants' names and clans.
Training fields matched. The ignored report is
`data/datasets/battles.sqlite3.legacy-check.json`.

After the user approved cleanup, 94 inventoried legacy files totaling
57,652,694,759 bytes were removed. The training gzips used by the published
studies were retained. All pending tags from the former crawl queues were
saved in `data/raw/legacy_queued_players_20261224.tsv.gz`, with a copy beside
the backup. Keep both copies. The archive has 5,763,354 queue entries covering
3,624,618 distinct players.

The historical fetched-player lists are in
`data/raw/legacy_fetched_players_20261224.jsonl.gz`. A second copy sits beside
`E:/Backups and Storage/clash-battle-store-player-table-20261224/battles.sqlite3`.
Both copies were checked against all 1,101,439 fetched entries before the
per-crawl queues were removed. Each JSON line contains the crawl name, original
queue sequence, player tag, and recorded fetch time. A null fetch time means the
legacy queue did not record one. The bot study and mode capture read this archive
in queue order to reproduce their historical player samples.

Keep the pre-cleanup store backup beside the fetched-player archive. Its
SHA-256 was verified before the queue removal and matched the pre-migration
snapshot that passed `quick_check` on C:.

```text
258E335D51AF8F1B7AD44168BCAA5ADCC055BBEF2D07A868FA534393E40EDDF1
```

The interrupted `ranked_20261224` record now has a finish time taken from its
last recorded fetch. Its stats retain the request counters, player outcomes,
population coverage, and elapsed time. The cleanup preserved the deck,
sighting, and crawl counts at 30,743,797, 31,559,489, and 73 respectively.
SQLite's `quick_check` passed on the live store after cleanup. Freed pages
remain available for SQLite to reuse.

`data/` measured 65,435,312,289 bytes before deletion. Subtracting the approved
deletions leaves 7,782,617,530 bytes before intervening growth. The later
measurement counted 14,307,372,976 bytes in accessible files while Ranked
collection was growing the store. A historical test directory could not be
fully enumerated.
