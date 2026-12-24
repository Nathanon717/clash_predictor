# Battle store operations

The collector and fresh tests share `data/datasets/battles.sqlite3`. Each
`#TAG_<battleTime>` identifies one player's deck, so a battle may have two
stored perspectives. The first saved observation is immutable. A crawl records
its first eligible sighting of each deck, including its sequence and collection
log, even when another crawl already saved the deck. Players discovered in
known battles can still enter the frontier.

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

The December 24 Ranked crawl uses the name `ranked_20261224`. Leave an active
collector running and keep its database in place. If it exits before reaching
its limit, check its log and resume the same crawl when the original process
is no longer running.

```powershell
python collect.py --resume ranked_20261224 --max-store-gb 50
```

The limit is 50 decimal GB for the main database file. The `-wal` and `-shm`
sidecars are not counted, because a long read can inflate the WAL for a while.
The collector persists the queue and can wait through API outages. The
collector's final full-store replay ran at 6,586 decks/s (75.1% of the former
collector in the unpaced test). It exceeded the 5,000 decks/s threshold used
for the migration. With API-paced requests it reached 3,110 decks/s (98.5%).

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

`data/` measured 65,435,312,289 bytes before deletion. Subtracting the approved
deletions leaves 7,782,617,530 bytes before intervening growth. The later
measurement counted 14,307,372,976 bytes in accessible files while Ranked
collection was growing the store. A historical test directory could not be
fully enumerated.
