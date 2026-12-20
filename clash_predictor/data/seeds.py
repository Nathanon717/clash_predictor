"""Local crawl evidence and bootstrap candidate ranking."""

import json
import re
from datetime import datetime, timedelta
from pathlib import Path

from clash_predictor.config import DATA_DIR
from clash_predictor.data.catalogue import _read, _write

POOL_PATH = Path(DATA_DIR) / "raw" / "seed_pool.json"
HINTS_PATH = Path(DATA_DIR) / "raw" / "arena_seeds.json"
POOL_LIMIT = 500
# Each Ranked league also keeps its own most active players, so a sparse league
# is not trimmed away by a crowded one and can refill its crawl lane.
LEAGUE_POOL_LIMIT = 100
RESERVE_BATCH = 25
EVIDENCE_DAYS = 14
RETRY_DAYS = 7
LEADERBOARD_LIMIT = 24
PLAYER_TAG = re.compile(r"#?[A-Z0-9]+")


def player_tag(value):
    if isinstance(value, str) and PLAYER_TAG.fullmatch(value.upper()):
        return "#" + value.upper().lstrip("#")
    return None


def leaderboard_paths(selection):
    if selection.leagues:
        # A current rank cannot supply a missing battle-time owner league.
        return ()
    paths = []
    if not selection.modes or "ladder" in selection.modes:
        paths.append("/locations/global/rankings/players")
    if not selection.trophies and (not selection.modes or "ranked" in selection.modes):
        paths.append("/locations/global/pathoflegend/players")
    return paths


def _read_object(path, warnings):
    try:
        value = _read(path)
        if not isinstance(value, dict):
            raise ValueError
        return value
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError):
        warnings.append(f"could not read {path.name}")
        return {}


def _league(row):
    league = row.get("league")
    return league if type(league) is int and league >= 1 else None


def _date(value):
    return value if isinstance(value, str) else ""


def _trophies_match(counts, ranges):
    if not ranges:
        return True
    if not isinstance(counts, dict):
        return False
    return any(
        (lower is None or value >= lower) and (upper is None or value <= upper)
        for value in (int(key) for key in counts if re.fullmatch(r"[0-9]{1,12}", key))
        for lower, upper in ranges
    )


class SeedPool:
    def __init__(self, selection, now):
        self.selection = selection
        self.now = now
        current = datetime.fromisoformat(now.replace("Z", "+00:00"))
        self.fresh_since = (current - timedelta(days=EVIDENCE_DAYS)).isoformat()[:10]
        self.retry_before = (current - timedelta(days=RETRY_DAYS)).isoformat()[:10]
        self.key = json.dumps({key: value for key, value in selection.settings.items()
                               if not key.startswith("resolved_")}, sort_keys=True)
        self.warnings = []
        stored = _read_object(POOL_PATH, self.warnings)
        entries = stored.get("players")
        self.entries = {
            tag: row for tag, row in entries.items()
            if player_tag(tag) == tag and isinstance(row, dict)
        } if stored.get("version") == 1 and isinstance(entries, dict) else {}
        self.sources = dict.fromkeys(self.entries, "pool")
        self.hints = {}
        for arena, tags in _read_object(HINTS_PATH, self.warnings).items():
            if isinstance(tags, list):
                for value in tags:
                    tag = player_tag(value)
                    if tag:
                        self.hints.setdefault(tag, set()).add(arena)
                        self.sources.setdefault(tag, "arena_hint")
        self.dirty = False
        self.changed = set()
        self.offered = set()
        self.trim_at = POOL_LIMIT * 2

    def add_leaderboard(self, tags, path):
        for tag in tags:
            if tag:
                self.sources.setdefault(tag, path)

    def choose(self, attempted, *, explore=False):
        options = [tag for tag in self.sources if tag not in attempted]
        if not options:
            return None
        if explore:
            due = [tag for tag in options
                   if "" < _date(self.entries.get(tag, {}).get("last_check")) < self.retry_before]
            if due:
                return min(due, key=lambda tag: self.entries[tag]["last_check"])
        return max(options, key=self._rank)

    def _rank(self, tag):
        row = self.entries.get(tag, {})
        checked = _date(row.get("last_check"))
        activity = _date(row.get("activity"))
        recent = activity >= self.fresh_since
        yields = row.get("yield")
        last_yield = yields.get(self.key) if isinstance(yields, dict) else None
        rate = 0
        sampled = False
        if isinstance(last_yield, dict) and _date(last_yield.get("checked")) >= self.fresh_since:
            matched, sample = last_yield.get("matched"), last_yield.get("sample")
            if type(matched) is int and type(sample) is int and 0 <= matched <= sample:
                rate = matched / max(sample, 1)
                sampled = True
        activity_suitable = not (self.selection.start and activity
                                 and activity < self.selection.start.isoformat()[:10])
        report = row.get("coverage")
        report = report if isinstance(report, dict) else {}
        modes, arenas = report.get("modes"), report.get("arenas")
        leagues = report.get("ranked_leagues") or report.get("ranked_battle_leagues")
        relevant = bool(report) and activity_suitable and (
            not self.selection.modes
            or isinstance(modes, dict) and set(self.selection.modes).intersection(modes)
        ) and (
            not self.selection.arenas
            or isinstance(arenas, dict) and set(self.selection.arenas).intersection(arenas)
        ) and _trophies_match(report.get("starting_trophies"), self.selection.trophies) and (
            not self.selection.leagues
            or isinstance(leagues, dict) and set(map(str, self.selection.leagues)).intersection(leagues)
        )
        hint = not self.selection.arenas or bool(
            self.hints.get(tag, set()).intersection(self.selection.arenas)
        )
        return (
            not (checked >= self.retry_before and row.get("outcome") in {"empty_log", "bad_tag"}),
            recent and activity_suitable and rate > 0,
            rate if recent and activity_suitable else 0,
            recent and bool(relevant) and not sampled,
            hint, self.sources[tag].startswith("/"), activity,
        )

    def discover(self, tag, fields, battle_time):
        row = self.entries.get(tag, {})
        if _date(row.get("activity")) >= battle_time:
            return
        if not row.get("last_success"):
            row["coverage"] = {
                name: {str(value): 1} if value is not None else {}
                for name, value in (("modes", fields.mode), ("arenas", fields.arena),
                                    ("starting_trophies", fields.trophies),
                                    ("ranked_leagues", fields.league if fields.league is not None
                                     else fields.battle_league))
            }
        row["activity"] = battle_time
        if fields.battle_league is not None:
            row["league"] = fields.battle_league
        self._remember(tag, row)

    def record(self, tag, outcome, report, sample, matched, activity):
        if outcome not in {"fetched", "empty_log", "bad_tag"}:
            return
        row = self.entries.get(tag, {})
        row.update(last_check=self.now, outcome=outcome)
        if outcome != "bad_tag":
            last_yields = row.get("yield")
            last_yields = last_yields if isinstance(last_yields, dict) else {}
            last_yields[self.key] = {"checked": self.now, "sample": sample, "matched": matched}
            most_recent = sorted(
                (key for key, value in last_yields.items() if isinstance(value, dict)),
                key=lambda key: (_date(last_yields[key].get("checked")), key == self.key),
                reverse=True,
            )[:4]
            row.update(last_success=self.now, coverage=report, sample=sample,
                       activity=max(_date(row.get("activity")), activity or ""))
            leagues = report.get("ranked_battle_leagues") if isinstance(report, dict) else None
            if isinstance(leagues, dict) and leagues:
                row["league"] = int(max(leagues, key=lambda key: (leagues[key], key)))
            row["yield"] = {key: last_yields[key] for key in most_recent}
        self._remember(tag, row)

    def _remember(self, tag, row):
        self.entries[tag] = row
        self.changed.add(tag)
        self.dirty = True
        if len(self.entries) > self.trim_at:
            self._trim()

    def leagues(self):
        return {row["league"] for row in self.entries.values() if _league(row) is not None}

    def reserve(self, league):
        """Untried pool players last seen in a league, most recently active first."""
        options = sorted(
            (tag for tag, row in self.entries.items()
             if _league(row) == league and tag not in self.offered
             and not (_date(row.get("last_check")) >= self.retry_before
                      and row.get("outcome") in {"empty_log", "bad_tag"})),
            key=lambda tag: _date(self.entries[tag].get("activity")), reverse=True,
        )[:RESERVE_BATCH]
        self.offered.update(options)
        return options

    def _trim(self):
        def rank(tag):
            row = self.entries[tag]
            return (_date(row.get("activity")), _date(row.get("last_success")),
                    _date(row.get("last_check")))

        ordered = sorted(self.entries, key=rank, reverse=True)
        keep = set(ordered[:POOL_LIMIT])
        per_league = {}
        for tag in ordered:
            league = _league(self.entries[tag])
            if league is not None and per_league.get(league, 0) < LEAGUE_POOL_LIMIT:
                per_league[league] = per_league.get(league, 0) + 1
                keep.add(tag)
        self.changed.update(self.entries.keys() - keep)
        self.entries = {tag: self.entries[tag] for tag in ordered if tag in keep}
        self.trim_at = max(POOL_LIMIT * 2, len(self.entries) * 2)

    def save(self):
        if self.dirty:
            self._trim()
            try:
                _write(POOL_PATH, {"version": 1, "players": self.entries})
            except OSError:
                self.warnings.append(f"could not save {POOL_PATH.name}")
