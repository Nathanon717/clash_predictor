"""Merge player facts independently by the time of the battle that states them."""

import unicodedata
from datetime import datetime, timezone
from functools import lru_cache


SCHEMA = (
    """CREATE TABLE IF NOT EXISTS players (
        tag PRIMARY KEY NOT NULL,
        name TEXT, name_key TEXT, clan_tag TEXT, clan_name TEXT,
        last_seen_at INTEGER, name_at INTEGER,
        mode TEXT, mode_at INTEGER,
        league INTEGER, league_at INTEGER,
        last_fetched_at TEXT, fetch_problem TEXT, fetch_result_at TEXT,
        trophies INTEGER, trophies_at INTEGER, arena TEXT, arena_at INTEGER
    ) WITHOUT ROWID""",
    """CREATE INDEX IF NOT EXISTS players_name ON players (name_key, last_seen_at DESC, tag)
       WHERE name_key IS NOT NULL""",
)
SELECTION_INDEXES = {
    "players_due_ranked": "(mode, league, last_fetched_at, tag)",
    "players_due_mode": "(mode, last_fetched_at, tag)",
}

LADDER_COLUMNS = {"trophies": "INTEGER", "trophies_at": "INTEGER",
                  "arena": "TEXT", "arena_at": "INTEGER"}


@lru_cache(maxsize=16384)
def name_key(name):
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", name).casefold())


@lru_cache(maxsize=16384)
def fetch_time(value):
    if value is None:
        return None
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    parsed = datetime.fromisoformat(value)
    parsed = parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
    return parsed.isoformat(timespec="microseconds").replace("+00:00", "Z")


def _text(value):
    return value if isinstance(value, str) and value else None


def battle_facts(tag, participant, seen_at, mode, league, arena=None):
    name = _text(participant.get("name")) if seen_at is not None else None
    clan = participant.get("clan")
    clan = clan if name is not None and isinstance(clan, dict) else {}
    mode = mode if seen_at is not None else None
    league = league if mode == "ranked" else None
    trophies = participant.get("startingTrophies")
    if mode != "ladder" or type(trophies) is not int or trophies < 0:
        trophies = None
    if mode != "ladder" or not isinstance(arena, str) or not arena.strip():
        arena = None
    return (tag, name, name_key(name) if name is not None else None,
            _text(clan.get("tag")), _text(clan.get("name")), seen_at,
            seen_at if name is not None else None, mode, seen_at if mode is not None else None,
            league, seen_at if league is not None else None,
            trophies, seen_at if trophies is not None else None,
            arena, seen_at if arena is not None else None)


_NEW_MODE = """excluded.mode_at IS NOT NULL AND
    (mode_at IS NULL OR (excluded.mode_at, excluded.mode) > (mode_at, mode))"""
_NEW_LEAGUE = """excluded.league IS NOT NULL AND
    (league IS NULL OR (excluded.league_at IS NOT NULL AND league_at IS NULL)
     OR (excluded.league_at IS league_at AND excluded.league > league)
     OR excluded.league_at > league_at)"""


def _battle_upsert(*, indexed_facts=True):
    # Equal timestamps can appear in both saved perspectives. Compare the facts
    # themselves as a stable tie break. An undated league is a fallback.
    groups = (
        (("last_seen_at",), "excluded.last_seen_at IS NOT NULL AND "
         "(last_seen_at IS NULL OR excluded.last_seen_at > last_seen_at)"),
        (("name", "name_key", "clan_tag", "clan_name", "name_at"),
         """excluded.name_at IS NOT NULL AND (name_at IS NULL OR
            (excluded.name_at, excluded.name, coalesce(excluded.clan_tag, ''),
             coalesce(excluded.clan_name, '')) >
            (name_at, name, coalesce(clan_tag, ''), coalesce(clan_name, '')))"""),
        (("mode", "mode_at"), _NEW_MODE) if indexed_facts else
        (("mode_at",), f"excluded.mode IS mode AND ({_NEW_MODE})"),
        (("league", "league_at"), _NEW_LEAGUE) if indexed_facts else
        (("league_at",), f"excluded.league IS league AND ({_NEW_LEAGUE})"),
        (("trophies", "trophies_at"), """excluded.trophies_at IS NOT NULL AND
         (trophies_at IS NULL OR (excluded.trophies_at, excluded.trophies) > (trophies_at, trophies))"""),
        (("arena", "arena_at"), """excluded.arena_at IS NOT NULL AND
         (arena_at IS NULL OR (excluded.arena_at, excluded.arena) > (arena_at, arena))"""),
    )
    updates = ", ".join(
        f"{column} = CASE WHEN {condition} THEN excluded.{column} ELSE {column} END"
        for columns, condition in groups for column in columns
    )
    changes = " OR ".join(f"({condition})" for _, condition in groups)
    return f"""INSERT INTO players
        (tag, name, name_key, clan_tag, clan_name, last_seen_at, name_at, mode, mode_at,
         league, league_at, trophies, trophies_at, arena, arena_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(tag) DO UPDATE SET {updates} WHERE {changes}"""


BATTLE_UPSERT = _battle_upsert()

_BATTLE_METADATA_UPSERT = _battle_upsert(indexed_facts=False)
_BATTLE_SELECTION_UPSERT = f"""INSERT INTO players (tag, mode, mode_at, league, league_at)
    VALUES (?, ?, ?, ?, ?)
    ON CONFLICT(tag) DO UPDATE SET
      mode = CASE WHEN {_NEW_MODE} THEN excluded.mode ELSE mode END,
      mode_at = CASE WHEN {_NEW_MODE} THEN excluded.mode_at ELSE mode_at END,
      league = CASE WHEN {_NEW_LEAGUE} THEN excluded.league ELSE league END,
      league_at = CASE WHEN {_NEW_LEAGUE} THEN excluded.league_at ELSE league_at END
    WHERE (excluded.mode IS NOT mode AND ({_NEW_MODE}))
       OR (excluded.league IS NOT league AND ({_NEW_LEAGUE}))"""


def save_battle_facts(db, facts):
    # SQLite maintains indexes for every column mentioned by UPDATE. Save the
    # timestamps and other facts separately so a newer sighting in the same
    # mode and league doesn't rewrite the due indexes.
    db.executemany(_BATTLE_METADATA_UPSERT, facts)
    latest = {}
    for tag, _, _, _, _, _, _, mode, mode_at, league, league_at, *_ in facts:
        if mode is None:
            continue
        old_mode, old_mode_at, old_league, old_league_at = latest.get(tag, (None, -1, None, -1))
        if old_mode is None or (mode_at, mode) > (old_mode_at, old_mode):
            old_mode, old_mode_at = mode, mode_at
        if league is not None and (old_league is None or (league_at, league) > (old_league_at, old_league)):
            old_league, old_league_at = league, league_at
        latest[tag] = old_mode, old_mode_at, old_league, None if old_league is None else old_league_at
    db.executemany(_BATTLE_SELECTION_UPSERT, ((tag, *fields) for tag, fields in latest.items()))


_NEW_FETCH_RESULT = """fetch_problem IS NOT 'invalid' AND (
    excluded.fetch_problem IS 'invalid'
    OR (excluded.fetch_result_at IS NOT NULL AND fetch_result_at IS NULL)
    OR excluded.fetch_result_at > fetch_result_at
    OR (excluded.fetch_result_at IS fetch_result_at
        AND coalesce(excluded.fetch_problem, '') > coalesce(fetch_problem, '')))"""
_NEW_FETCH_TIME = """excluded.last_fetched_at IS NOT NULL AND
    (last_fetched_at IS NULL OR excluded.last_fetched_at > last_fetched_at)"""
FETCH_UPSERT = f"""INSERT INTO players (tag, last_fetched_at, fetch_problem, fetch_result_at)
    VALUES (?, ?, ?, ?)
    ON CONFLICT(tag) DO UPDATE SET
      last_fetched_at = CASE WHEN {_NEW_FETCH_TIME}
                             THEN excluded.last_fetched_at ELSE last_fetched_at END,
      fetch_problem = CASE WHEN {_NEW_FETCH_RESULT}
                           THEN excluded.fetch_problem ELSE fetch_problem END,
      fetch_result_at = CASE WHEN {_NEW_FETCH_RESULT}
                             THEN excluded.fetch_result_at ELSE fetch_result_at END
    WHERE ({_NEW_FETCH_TIME}) OR ({_NEW_FETCH_RESULT})"""
