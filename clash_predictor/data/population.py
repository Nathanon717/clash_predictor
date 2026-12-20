"""Battle-time population selection for collection and offline preparation."""

import argparse
from collections import Counter
from datetime import date, datetime, time, timedelta, timezone

from clash_predictor.data.catalogue import utc_now


MODES = {
    "PvP": "ladder",
    "pathOfLegend": "ranked",
    "riverRacePvP": "clan-war",
    "casual1v1": "casual",
}
MODE_ALIASES = {battle_type.lower(): mode for battle_type, mode in MODES.items()}
MODE_ALIASES.update({mode: mode for mode in MODES.values()})


def _mode(value):
    try:
        return MODE_ALIASES[value.lower()]
    except KeyError:
        raise argparse.ArgumentTypeError("choose ladder, ranked, clan-war or casual") from None


def _integer(value, minimum=0):
    number = int(value)
    if number < minimum:
        raise ValueError(f"expected an integer of at least {minimum}")
    return number


def _league(value):
    return _integer(value, minimum=1)


def _trophy_range(value):
    try:
        lower, upper = (int(bound) if bound else None for bound in value.split(":"))
        if lower is None and upper is None:
            raise ValueError
        if any(bound is not None and bound < 0 for bound in (lower, upper)):
            raise ValueError
        if lower is not None and upper is not None and lower > upper:
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError("expected MIN:MAX with at least one nonnegative bound") from None
    return lower, upper


def _timestamp(value):
    if isinstance(value, str) and "T" in value:
        if value.endswith("Z"):
            value = value[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(value)
            if parsed.utcoffset() == timedelta(0):
                return parsed
        except ValueError:
            pass
    return None


def _date_bound(value, *, end=False):
    if value is None:
        return None
    timestamp = _timestamp(value)
    if timestamp is not None:
        return timestamp
    try:
        day = date.fromisoformat(value)
        if value == day.isoformat():
            return datetime.combine(day, time.max if end else time.min, timezone.utc)
    except ValueError:
        pass
    raise ValueError("use YYYY-MM-DD or an ISO 8601 UTC timestamp for battle bounds")


def _utc(value):
    return value.isoformat().replace("+00:00", "Z") if value is not None else None


def add_arguments(parser):
    group = parser.add_argument_group("population filters")
    group.add_argument("--mode", action="append", type=_mode,
                       help="ladder, ranked, clan-war or casual (repeatable)")
    group.add_argument("--arena", action="append", help="exact battle arena name (repeatable)")
    group.add_argument("--trophies", action="append", type=_trophy_range, metavar="MIN:MAX",
                       help="deck owner's inclusive starting trophy range (repeatable)")
    group.add_argument("--league", action="append", type=_league,
                       help="deck owner's Ranked battle-time league number (repeatable)")
    group.add_argument("--battle-from", help="inclusive UTC date or timestamp")
    group.add_argument("--battle-to", help="inclusive UTC date or timestamp")
    group.add_argument("--max-battle-age", type=_integer, metavar="DAYS",
                       help="maximum battle age in whole days at run start")


class Population:
    def __init__(self, *, modes=(), arenas=(), trophies=(), leagues=(),
                 battle_from=None, battle_to=None, max_age=None):
        self.modes = tuple(dict.fromkeys(modes))
        self.arenas = tuple(dict.fromkeys(arenas))
        self.trophies = tuple(dict.fromkeys(trophies))
        self.leagues = tuple(dict.fromkeys(leagues))
        if self.leagues and self.modes and "ranked" not in self.modes:
            raise ValueError("--league requires ranked among the selected modes")
        self.start = _date_bound(battle_from)
        self.end = _date_bound(battle_to, end=True)
        if self.start is not None and self.end is not None and self.start > self.end:
            raise ValueError("--battle-from must be at or before --battle-to")
        if max_age is not None:
            now = _timestamp(utc_now())
            oldest = now - timedelta(days=max_age)
            self.start = max(self.start or oldest, oldest)
            self.end = min(self.end or now, now)
            if self.start > self.end:
                raise ValueError("the explicit battle bounds do not overlap --max-battle-age")
        self.settings = {
            "modes": list(self.modes), "arenas": list(self.arenas),
            "trophy_ranges": [list(bounds) for bounds in self.trophies],
            "ranked_leagues": list(self.leagues),
            "battle_from": battle_from, "battle_to": battle_to, "max_battle_age_days": max_age,
            "resolved_battle_from": _utc(self.start), "resolved_battle_to": _utc(self.end),
        }

    @classmethod
    def from_args(cls, args):
        return cls(modes=args.mode or (), arenas=args.arena or (), trophies=args.trophies or (),
                   leagues=args.league or (), battle_from=args.battle_from,
                   battle_to=args.battle_to, max_age=args.max_battle_age)

    @classmethod
    def from_settings(cls, settings):
        selection = cls(modes=settings["modes"], arenas=settings["arenas"],
                        trophies=map(tuple, settings["trophy_ranges"]),
                        leagues=settings["ranked_leagues"],
                        battle_from=settings["resolved_battle_from"],
                        battle_to=settings["resolved_battle_to"])
        selection.settings = settings
        return selection

    def rejection(self, fields):
        if self.modes:
            if fields.mode is None:
                return "missing_mode"
            if fields.mode not in self.modes:
                return "mode"
        if self.arenas:
            if fields.arena is None:
                return "missing_arena"
            if fields.arena not in self.arenas:
                return "arena"
        if self.trophies:
            if fields.trophies is None:
                return "missing_trophies"
            if not any((lower is None or fields.trophies >= lower)
                       and (upper is None or fields.trophies <= upper)
                       for lower, upper in self.trophies):
                return "trophies"
        if self.leagues:
            if fields.mode != "ranked":
                return "missing_mode" if fields.mode is None else "ranked_league"
            # The API no longer always sends the owner's league; the battle's league stands in.
            league = fields.league if fields.league is not None else fields.battle_league
            if league is None:
                return "missing_ranked_league"
            if league not in self.leagues:
                return "ranked_league"
        if self.start is not None or self.end is not None:
            if fields.battle_time is None:
                return "missing_battle_time"
            if ((self.start is not None and fields.battle_time < self.start)
                    or (self.end is not None and fields.battle_time > self.end)):
                return "battle_time"
        return None


def _object(value):
    return value if isinstance(value, dict) else {}


def _number(value, minimum):
    return value if type(value) is int and value >= minimum else None


class BattleFields:
    def __init__(self, observation):
        battle_type = observation.get("battle_type")
        self.mode = MODES.get(battle_type) if isinstance(battle_type, str) else None
        arena = _object(observation.get("arena")).get("name")
        self.arena = arena if isinstance(arena, str) and arena.strip() else None
        owner = _object(observation.get("player"))
        self.trophies = _number(owner.get("startingTrophies"), 0)
        self.league = _number(owner.get("leagueNumber"), 1) if self.mode == "ranked" else None
        self.battle_league = (
            _number(observation.get("league_number"), 1) if self.mode == "ranked" else None
        )
        self.battle_time = _timestamp(observation.get("battle_time"))


class PopulationCoverage:
    def __init__(self, report=None):
        report = report or {}
        self.modes = Counter(report.get("modes"))
        self.arenas = Counter(report.get("arenas"))
        self.trophies = Counter({int(key): n for key, n in report.get("starting_trophies", {}).items()})
        self.leagues = Counter({int(key): n for key, n in report.get("ranked_leagues", {}).items()})
        self.battle_leagues = Counter({
            int(key): n for key, n in report.get("ranked_battle_leagues", {}).items()
        })
        self.missing = Counter(report.get("missing_fields"))
        self.start = _timestamp(report.get("battle_from"))
        self.end = _timestamp(report.get("battle_to"))

    def record(self, fields):
        for label, value, counts in (
            ("mode", fields.mode, self.modes),
            ("arena", fields.arena, self.arenas),
            ("trophies", fields.trophies, self.trophies),
        ):
            if value is None:
                self.missing[label] += 1
            else:
                counts[value] += 1
        if fields.mode == "ranked":
            for label, value, counts in (
                ("ranked_league", fields.league, self.leagues),
                ("ranked_battle_league", fields.battle_league, self.battle_leagues),
            ):
                if value is None:
                    self.missing[label] += 1
                else:
                    counts[value] += 1
        timestamp = fields.battle_time
        if timestamp is None:
            self.missing["battle_time"] += 1
        else:
            self.start = min(self.start or timestamp, timestamp)
            self.end = max(self.end or timestamp, timestamp)

    def report(self):
        return {
            "modes": dict(self.modes), "arenas": dict(self.arenas),
            "starting_trophies": {str(key): self.trophies[key] for key in sorted(self.trophies)},
            "ranked_leagues": {str(key): self.leagues[key] for key in sorted(self.leagues)},
            "ranked_battle_leagues": {
                str(key): self.battle_leagues[key] for key in sorted(self.battle_leagues)
            },
            "battle_from": _utc(self.start), "battle_to": _utc(self.end),
            "missing_fields": dict(self.missing),
        }


def _trophy_summary(histogram):
    counts = sorted((int(key), n) for key, n in histogram.items())
    total = sum(n for _, n in counts)
    if not total:
        return {"count": 0}
    summary, seen, marks = {"count": total, "min": counts[0][0]}, 0, iter((0.1, 0.5, 0.9))
    mark = next(marks)
    for value, n in counts:
        seen += n
        while mark is not None and seen >= mark * total:
            summary[{0.1: "p10", 0.5: "median", 0.9: "p90"}[mark]] = value
            mark = next(marks, None)
    summary["max"] = counts[-1][0]
    return summary


def printable(report):
    """Replace per-trophy histograms with quantiles; saved metadata keeps the full histograms."""
    if isinstance(report, dict):
        return {key: _trophy_summary(value) if key == "starting_trophies" and isinstance(value, dict)
                else printable(value) for key, value in report.items()}
    if isinstance(report, list):
        return [printable(value) for value in report]
    return report
