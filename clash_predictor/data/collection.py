"""Breadth-first battle-log crawl against the Clash Royale API."""

import argparse
import json
import math
import re
import signal
import sqlite3
import sys
import time
from collections import Counter
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
from queue import Empty, Queue
from statistics import median
from threading import Condition, Event, Lock, Thread, current_thread, main_thread
from uuid import uuid4

import requests

from clash_predictor.config import API_BASE, EXCLUDED_TAGS, get_api_key
from clash_predictor.data import players, population, seeds
from clash_predictor.data.battle_store import STORE_PATH, BattleStore, _microseconds, _tag_key, _untag_key
from clash_predictor.data.catalogue import load_snapshot, refresh_catalogue, utc_now
from clash_predictor.data.collection_state import CrawlState, available_name, close_abandoned_crawls, crawl_lock
from clash_predictor.data.observations import SOURCE_SCHEMA, build_observation, legacy_deck

BATTLE_TIME = re.compile(r"[0-9]{8}T[0-9]{6}\.[0-9]{3}Z")
EXIT_CODES = {"target_reached": 0, "exhausted": 1, "api_failure": 2, "timeout": 3,
              "size_limit": 0, "output_error": 4, "invalid_filters": 2, "interrupted": 130}
STARTUP_REQUESTS = 12
DISCOVERY_REQUESTS = 24
STARTING_PLAYERS = 3
RESEED_INTERVAL = 8
DRY_LIMIT = 80
LEADERBOARD_SCOPES = ("global", "countries")
# A crawl starts with this many parallel requests and adapts up to --workers.
STARTING_CONCURRENCY = 8
DEFAULT_WORKERS = 32
THROTTLE_HOLD_S = 60
# Finished logs are committed together, whichever limit comes first.
COMMIT_LOGS = 25
COMMIT_INTERVAL_S = 1
# Space out progress reports during fast crawls.
PROGRESS_INTERVAL_S = 5
REFETCH_AFTER = timedelta(hours=4)
RETRY_WAIT_S = 60
# Pauses spent on one seed request before it is given up as that request's own fault.
SEED_PAUSES = 3
HEALTHY_LOGS = {"fetched", "empty_log"}


def _retry_after(response):
    value = response.headers.get("Retry-After")
    if value is not None:
        try:
            return max(0, float(value))
        except ValueError:
            try:
                return max(0, parsedate_to_datetime(value).timestamp() - time.time())
            except (TypeError, ValueError, OverflowError, OSError):
                pass
    return 0


class Concurrency:
    """How many requests may run at once, adapted to how the API responds.

    Grows by a quarter per window of responses while latency stays near the best
    seen. Shrinks when latency doubles or a tenth of a window fails, though never
    below the starting level, and halves on a throttled response, which also
    pauses growth. The caller holds the client's lock around every method.
    """

    def __init__(self, maximum):
        self.maximum = maximum
        self.floor = self.limit = min(STARTING_CONCURRENCY, maximum)
        self.baseline = None
        self.hold_until = self.cut_until = 0
        self._restart()

    def _restart(self):
        self.latencies = []
        self.failures = 0

    def record(self, outcome, latency, now):
        if outcome == "throttled":
            # Requests already in flight when the limit was cut can be throttled too.
            if now >= self.cut_until:
                self.limit = max(1, self.limit // 2)
                self.cut_until = now + 5
            self.hold_until = now + THROTTLE_HOLD_S
            self._restart()
            return
        if outcome in {"server_error", "transport_error"}:
            self.failures += 1
        else:
            self.latencies.append(latency)
        samples = len(self.latencies) + self.failures
        if samples < 4 * self.limit:
            return
        failing = self.failures * 10 > samples
        typical = median(self.latencies) if self.latencies else None
        if typical is not None:
            self.baseline = typical if self.baseline is None else min(self.baseline, typical)
        if failing or typical > 2 * self.baseline:
            if self.limit > self.floor:
                self.limit = max(self.floor, self.limit * 3 // 4)
            elif not failing:
                # The API is slower even at the starting level, so measure from here.
                self.baseline = typical
        elif now >= self.hold_until:
            self.limit = min(self.maximum, self.limit + max(1, self.limit // 4))
        self._restart()


class BattleLogClient:
    def __init__(self, deadline, headers, max_workers=STARTING_CONCURRENCY, *, pause_on_failure=False):
        self.deadline = deadline
        self.headers = headers
        self.stopped = Event()
        self.interrupted = Event()
        self.authentication_failed = Event()
        self.unavailable = Event()
        self.pause_on_failure = pause_on_failure
        self.lock = Lock()
        self.slot_free = Condition(self.lock)
        self.concurrency = Concurrency(max_workers)
        self.active = 0
        self.throttled_until = 0
        self.requests = self.retries = self.answers = 0
        self.errors = Counter()
        self.player_outcomes = Counter()
        self.fetch_problems = []

    def remaining(self):
        return None if self.deadline is None else max(0, self.deadline - time.monotonic())

    def halted(self):
        return (self.interrupted.is_set() or self.remaining() == 0 or self.authentication_failed.is_set()
                or self.unavailable.is_set())

    def window(self):
        """Logs to keep in flight: one per running request plus spares for idle workers."""
        with self.lock:
            return 2 * self.concurrency.limit - 1

    def _end_request(self, outcome, latency):
        with self.lock:
            self.active -= 1
            self.concurrency.record(outcome, latency, time.monotonic())
            self.slot_free.notify_all()

    def _begin_request(self, ready_at, retry):
        while True:
            with self.lock:
                remaining = self.remaining()
                if self.stopped.is_set() or self.halted():
                    return None
                delay = max(ready_at, self.throttled_until) - time.monotonic()
                if delay <= 0 and self.active >= self.concurrency.limit:
                    self.slot_free.wait(0.25 if remaining is None else min(0.25, remaining))
                    continue
                if delay <= 0:
                    self.active += 1
                    self.requests += 1
                    self.retries += retry
                    return 15 if remaining is None else min(15, remaining)
            self.stopped.wait(min(delay, 15) if remaining is None else min(delay, remaining, 15))

    def fetch(self, tag, session, *, attempts=3):
        return self._get(f"/players/%23{tag[1:]}/battlelog", session, attempts=attempts)

    def leaderboard(self, path, session):
        return self._get(f"{path}?limit={seeds.LEADERBOARD_LIMIT}", session, attempts=1,
                         leaderboard=True)

    def _get(self, path, session, *, attempts, leaderboard=False):
        ready_at = 0
        answers = self.answers
        for attempt in range(attempts):
            timeout = self._begin_request(ready_at, attempt > 0)
            if timeout is None:
                return "cancelled", None
            delay = 1.5 * (attempt + 1)
            retryable = True
            started = time.monotonic()
            outcome = "transport_error"
            try:
                response = session.get(f"{API_BASE}{path}", headers=self.headers, timeout=timeout)
                status = response.status_code
                outcome = ("throttled" if status == 429 else
                           "server_error" if 500 <= status < 600 else "answered")
            except requests.RequestException:
                pass
            finally:
                self._end_request(outcome, time.monotonic() - started)
            if outcome != "transport_error":
                if status == 200:
                    try:
                        rows = response.json()
                    except (ValueError, RecursionError):
                        rows = None
                    if leaderboard:
                        rows = rows.get("items") if isinstance(rows, dict) else None
                    if isinstance(rows, list):
                        with self.lock:
                            self.answers += 1
                        return ("fetched" if rows else "empty_log"), rows
                    outcome, retryable = "malformed_response", False
                elif status in (401, 403):
                    outcome, retryable = "authentication_failed", False
                elif status in (400, 404):
                    outcome, retryable = ("unavailable" if leaderboard else "bad_tag"), False
                elif status == 429:
                    outcome = "throttled"
                    delay = max(2.0 * (attempt + 1), _retry_after(response))
                elif 500 <= status < 600:
                    outcome = "server_error"
                    delay = max(delay, _retry_after(response))
                else:
                    outcome, retryable = "http_error", False

            with self.lock:
                if not self.stopped.is_set() and self.remaining() != 0:
                    self.errors[outcome] += 1
                    if leaderboard and outcome == "authentication_failed":
                        self.authentication_failed.set()
                    ready_at = time.monotonic() + delay
                    if outcome == "throttled":
                        self.throttled_until = max(self.throttled_until, ready_at)
                    # Other requests succeeding meanwhile means one bad log, not an outage.
                    if (self.pause_on_failure and outcome not in {"bad_tag", "unavailable"}
                            and (not retryable or attempt + 1 == attempts)
                            and (self.answers == answers or outcome == "authentication_failed")):
                        self.unavailable.set()
                        self.slot_free.notify_all()
            if not retryable:
                break
        return outcome, None

    def record_player(self, outcome, tag, *, publish=None):
        with self.lock:
            if outcome == "cancelled" or self.stopped.is_set() or self.remaining() == 0:
                return
            self.player_outcomes[outcome] += 1
            if outcome not in HEALTHY_LOGS:
                self.fetch_problems.append((tag, outcome, utc_now()))
            if publish is not None:
                publish()
            if outcome == "authentication_failed":
                self.authentication_failed.set()

    def take_fetch_problems(self):
        with self.lock:
            problems, self.fetch_problems = self.fetch_problems, []
            return problems

    def stop(self):
        with self.lock:
            self.stopped.set()
            self.slot_free.notify_all()


@contextmanager
def _drain_on_interrupt(client):
    """Stop dispatching on Ctrl+C and commit logs already returned by workers."""
    if current_thread() is not main_thread() or signal.getsignal(signal.SIGINT) != signal.default_int_handler:
        yield
        return

    def interrupt(_signum, _frame):
        client.interrupted.set()

    previous = signal.signal(signal.SIGINT, interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def _fetch_logs(client, jobs, results):
    # A worker owns its session. The caller can return at the deadline even if
    # a request is stuck in a network operation that requests cannot cancel.
    with requests.Session() as session:
        while not client.stopped.is_set():
            tag = jobs.get()
            if tag is None:
                break
            try:
                outcome, battles = client.fetch(tag, session)
            except Exception as error:
                results.put((tag, error, None))
            else:
                client.record_player(
                    outcome, tag, publish=lambda: results.put((tag, outcome, battles)),
                )


def _battle_logs(frontier, client, max_workers, refill, flush):
    """Yield completed requests in arrival order, including results queued at shutdown."""
    jobs, results = Queue(), Queue()
    workers = [
        Thread(target=_fetch_logs, args=(client, jobs, results), daemon=True)
        for _ in range(max_workers)
    ]
    for worker in workers:
        worker.start()
    in_flight = 0

    def stop():
        client.stop()
        for _ in workers:
            jobs.put(None)

    def drain():
        while True:
            try:
                result = results.get_nowait()
            except Empty:
                return
            if not isinstance(result[1], Exception) and result[1] != "cancelled":
                yield result

    try:
        try:
            while not client.halted() and not client.stopped.is_set():
                while in_flight < client.window() and not client.halted():
                    if frontier.work.limited:
                        break
                    tag = frontier.pop()
                    if tag is None:
                        flush()
                        if not frontier.work.limited:
                            tag = frontier.pop()
                        if tag is None and not in_flight and refill():
                            tag = frontier.pop()
                    if tag is None or frontier.work.limited or client.halted():
                        break
                    in_flight += 1
                    jobs.put(tag)
                if not in_flight or frontier.work.limited:
                    break
                remaining = client.remaining()
                try:
                    result = results.get(timeout=0.25 if remaining is None else min(0.25, remaining))
                except Empty:
                    flush(timed=True)
                    continue
                in_flight -= 1
                if isinstance(result[1], Exception):
                    raise result[1]
                if result[1] != "cancelled":
                    yield result
        except KeyboardInterrupt:
            stop()
            yield from drain()
            raise
        stop()
        yield from drain()
    finally:
        if not client.stopped.is_set():
            stop()


def leaderboard_players(scope, headers, attempts=5):
    """Tags on the global Path of Legends leaderboard, plus every country's with "countries"."""
    with requests.Session() as session:
        def get(path):
            for attempt in range(attempts):
                try:
                    response = session.get(f"{API_BASE}{path}", headers=headers, timeout=30)
                except requests.RequestException:
                    response = None
                if response is not None:
                    if response.status_code == 200:
                        try:
                            items = response.json().get("items")
                        except (ValueError, AttributeError):
                            items = None
                        if isinstance(items, list):
                            return items
                    elif response.status_code in (401, 403):
                        raise ValueError("API key rejected while reading leaderboards")
                    elif response.status_code == 404:
                        return []
                if attempt + 1 < attempts:
                    time.sleep(2.0 * (attempt + 1))
            raise ValueError(f"could not read {path.split('?')[0]}")

        paths = ["/locations/global/pathoflegend/players"]
        if scope == "countries":
            paths += [f"/locations/{item['id']}/pathoflegend/players" for item in get("/locations")
                      if isinstance(item, dict) and item.get("isCountry") and "id" in item]
        tags = {}
        for done, path in enumerate(paths, 1):
            for item in get(f"{path}?limit=1000"):
                tag = seeds.player_tag(item.get("tag")) if isinstance(item, dict) else None
                if tag:
                    tags.setdefault(tag, None)
            if done % 25 == 0 or done == len(paths):
                print(f"Leaderboards: {done}/{len(paths)} read, {len(tags):,} players",
                      file=sys.stderr, flush=True)
    return list(tags)


def _battle_timestamp(value):
    if not isinstance(value, str):
        raise ValueError("invalid battle timestamp")
    return _parse_battle_timestamp(value)


@lru_cache(maxsize=4096)
def _parse_battle_timestamp(value):
    if not BATTLE_TIME.fullmatch(value):
        raise ValueError("invalid battle timestamp")
    timestamp = datetime.strptime(value, "%Y%m%dT%H%M%S.%fZ").replace(tzinfo=timezone.utc)
    return timestamp.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _log_span(battles):
    """Size of a fetched battle log and the times of its oldest and newest battles."""
    times = []
    for battle in battles or ():
        try:
            times.append(_battle_timestamp(battle.get("battleTime") if isinstance(battle, dict)
                                           else None))
        except ValueError:
            pass
    return {"size": len(battles or ()), "oldest": min(times, default=None),
            "newest": max(times, default=None)}


def _identity(battle):
    if not isinstance(battle, dict) or not isinstance(battle.get("type"), str):
        raise ValueError("invalid battle")
    if battle["type"] not in population.MODES or battle.get("deckSelection") != "collection":
        return None
    team, opponent = battle.get("team"), battle.get("opponent")
    if not isinstance(team, list) or not isinstance(opponent, list):
        raise ValueError("invalid participants")
    if len(team) != 1 or len(opponent) != 1:
        return None
    battle_time = battle.get("battleTime")
    tags = [seeds.player_tag(side.get("tag")) if isinstance(side, dict) else None
            for side in (opponent[0], team[0])]
    tag, opposing_tag = tags
    if not tag:
        raise ValueError("invalid observation identity")
    if not isinstance(team[0], dict) or tag == opposing_tag:
        raise ValueError("invalid opposing participant")
    return tag, opposing_tag, f"{tag}_{battle_time}", _battle_timestamp(battle_time)


def extract_deck(battle):
    """Convert an API battle to the original training row format."""
    player = battle["opponent"][0]
    return legacy_deck(
        f"{seeds.player_tag(player['tag'])}_{battle['battleTime']}",
        (battle.get("arena") or {}).get("name"),
        (battle.get("gameMode") or {}).get("name"),
        player["cards"], player.get("supportCards"),
    )


class Frontier:
    """Private candidates for seeds, leaderboards and fresh tests."""

    def __init__(self, work, tags, *, manual=()):
        self.work = work
        self.db = work.db
        self.candidates = {}
        self.queues = {}
        self.pending = {}
        self.focus = frozenset()
        self.reserve = None
        self.failed = set()
        self.fetched = set()
        self.manual = set(manual)
        self.turn = 0
        self.pops = 0
        self.discovered = 0
        with work.store._write():
            for tag in dict.fromkeys((*EXCLUDED_TAGS, *tags)):
                self.discover(tag, True)

    def discover(self, tag, relevant, league=None):
        self.db.execute("INSERT INTO players (tag) VALUES (?) ON CONFLICT(tag) DO NOTHING", (_tag_key(tag),))
        if tag in EXCLUDED_TAGS or tag in self.fetched or tag in self.pending or tag in self.failed:
            return
        previous = self.candidates.get(tag)
        if previous is None:
            self.discovered += 1
        else:
            relevant = relevant or previous[0]
            league = league if league is not None else previous[1]
        lane = relevant, league
        if lane != previous:
            if previous is not None:
                self.queues[previous].pop(tag)
            self.queues.setdefault(lane, {})[tag] = None
            self.candidates[tag] = lane

    def forget(self, tag):
        if (lane := self.candidates.pop(tag, None)) is not None:
            self.queues[lane].pop(tag)

    def attempted(self, tag):
        return tag in self.pending or tag in self.failed or tag in self.fetched or self.blocked(tag)

    def blocked(self, tag):
        if tag in EXCLUDED_TAGS:
            return True
        row = self.db.execute(
            "SELECT fetch_problem, last_fetched_at FROM players WHERE tag = ?", (_tag_key(tag),)
        ).fetchone()
        return row is not None and (row[0] == "invalid" or (
            not self.work.count_sightings and tag not in self.manual
            and row[1] is not None and row[1] > _refetch_before()
        ))

    def start(self, tag):
        self.pending[tag] = self.candidates.get(tag, (True, None))
        self.forget(tag)

    def complete(self, tag, outcome):
        self.pending.pop(tag, None)
        if outcome in HEALTHY_LOGS:
            self.manual.discard(tag)
            self.fetched.add(tag)
        else:
            self.failed.add(tag)

    def pop(self):
        lanes = sorted({league for _, league in self.queues} | self.focus,
                       key=lambda league: (league is not None, league))
        groups = ([league for league in lanes if league in self.focus],
                  [league for league in lanes if league not in self.focus])
        preferred = (self.pops + 1) % 4 != 0
        for group in groups:
            for offset in range(len(group)):
                league = group[(self.turn + offset) % len(group)]
                for reserve in (False, True):
                    if reserve:
                        if self.reserve is None or league is None:
                            break
                        for tag in self.reserve(league):
                            self.discover(tag, True, league)
                    for relevant in (preferred, not preferred):
                        queue = self.queues.get((relevant, league), {})
                        while queue:
                            tag = next(iter(queue))
                            if not self.attempted(tag):
                                self.start(tag)
                                self.turn += offset + 1
                                self.pops += 1
                                return tag
                            self.forget(tag)
        return None

    def __len__(self):
        return len(self.candidates)


def _refetch_before():
    return players.fetch_time((population._timestamp(utc_now()) - REFETCH_AFTER).isoformat())


class PlayerFrontier(Frontier):
    """Select due players without building a queue from the shared table."""

    def __init__(self, work, selection):
        super().__init__(work, ())
        self.selection = selection
        self.empty = set()
        modes = ("ranked",) if selection.leagues else selection.modes or tuple(population.MODES.values())
        leagues = list(selection.leagues)
        if "ranked" in modes and not leagues:
            # Seek directly to each league instead of scanning all its players.
            league = 0
            while row := self.db.execute(
                """SELECT league FROM players INDEXED BY players_due_ranked
                   WHERE mode = 'ranked' AND league > ? ORDER BY league LIMIT 1""", (league,)
            ).fetchone():
                league = row[0]
                leagues.append(league)
            leagues.append(None)
        self.lanes = [(mode, league) for mode in modes
                      for league in (leagues if mode == "ranked" else [None])]
        self.unknown = not (selection.leagues or selection.arenas or selection.trophies)

    def discover(self, tag, relevant, league=None):
        self.db.execute("INSERT INTO players (tag) VALUES (?) ON CONFLICT(tag) DO NOTHING", (_tag_key(tag),))

    def complete(self, tag, outcome):
        self.pending.pop(tag, None)
        if outcome not in HEALTHY_LOGS:
            self.failed.add(tag)

    def learn_leagues(self, facts):
        if self.selection.leagues or self.selection.modes and "ranked" not in self.selection.modes:
            return
        for lane in dict.fromkeys((mode, league) for _, _, _, _, _, _, _, mode, _, league, *_ in facts
                                  if mode == "ranked" and league is not None):
            if lane not in self.lanes:
                self.lanes.append(lane)

    def query(self, mode, league, never):
        index = "players_due_ranked" if mode == "ranked" else "players_due_mode"
        filters, values = ["mode IS ?", "fetch_problem IS NOT 'invalid'"], [mode]
        if mode == "ranked":
            filters.append("league IS ?")
            values.append(league)
        if never:
            filters.append("last_fetched_at IS NULL")
        else:
            filters.extend(("last_fetched_at IS NOT NULL", "last_fetched_at <= ?"))
            values.append(_refetch_before())
        if self.selection.arenas:
            filters.append(f"arena IN ({','.join('?' for _ in self.selection.arenas)})")
            values.extend(self.selection.arenas)
        if self.selection.trophies:
            filters.append("(" + " OR ".join("(trophies BETWEEN ? AND ?)"
                                             for _ in self.selection.trophies) + ")")
            for lower, upper in self.selection.trophies:
                values.extend((0 if lower is None else lower, 2**63 - 1 if upper is None else upper))
        where = " AND ".join(filters)
        return (f"SELECT tag FROM players INDEXED BY {index} WHERE {where} "
                "ORDER BY last_fetched_at, tag", values)

    def _head(self, lane, never):
        key = (*lane, never)
        if key in self.empty:
            return None
        sql, params = self.query(*lane, never)
        with closing(self.db.execute(sql, params)) as rows:
            for tag, in rows:
                tag = _untag_key(tag)
                if tag not in self.pending and tag not in self.failed and tag not in EXCLUDED_TAGS:
                    return tag
        self.empty.add(key)
        return None

    def pop(self):
        for lanes in (self.lanes, [(None, None)] if self.unknown else []):
            for never in (True, False):
                for offset in range(len(lanes)):
                    lane = lanes[(self.turn + offset) % len(lanes)]
                    if tag := self._head(lane, never):
                        self.start(tag)
                        self.turn += offset + 1
                        return tag
        return None

    def __bool__(self):
        return any(self._head(lane, never) for lane in self.lanes for never in (True, False)) or (
            self.unknown and any(self._head((None, None), never) for never in (True, False))
        )


def _probe_request(client, request):
    def fetch():
        with requests.Session() as session:
            return request(session)

    remaining = client.remaining()
    if remaining is None:
        return fetch()
    if remaining == 0:
        return "cancelled", None
    results = Queue()
    def deliver():
        try:
            result = fetch()
        except Exception as error:
            result = error
        results.put(result)

    Thread(target=deliver, daemon=True).start()
    while remaining:
        try:
            result = results.get(timeout=min(0.25, remaining))
        except Empty:
            remaining = client.remaining()
        else:
            if isinstance(result, Exception):
                raise result
            return result
    return "cancelled", None


class SeedDiscovery:
    def __init__(self, pool, frontier, client):
        self.pool = pool
        self.frontier = frontier
        self.client = client
        self.paths = seeds.leaderboard_paths(pool.selection)
        self.leaderboards = []
        self.probes = []
        self.requests = 0
        self.pending = None

    def reset_budget(self):
        self.requests = 0
        self.paths = seeds.leaderboard_paths(self.pool.selection)

    def choose(self, *, explore=False):
        attempted = {tag for tag in self.pool.sources if self.frontier.attempted(tag)}
        attempted.update(probe["tag"] for probe in self.probes if "pauses" in probe)
        return self.pool.choose(attempted, explore=explore)

    def _give_up(self):
        """Count a pause against the pending request; True once it has had its share."""
        if not self.client.unavailable.is_set() or self.client.authentication_failed.is_set():
            return False
        self.pending["pauses"] = self.pending.get("pauses", 0) + 1
        return self.pending["pauses"] >= SEED_PAUSES

    def _leaderboard(self, path):
        if self.pending is None:
            self.pending = {"path": path}
            self.requests += 1
        outcome, items = _probe_request(
            self.client, lambda session: self.client.leaderboard(path, session)
        )
        if outcome == "cancelled" or self.client.halted() and not self._give_up():
            return False
        tags = [seeds.player_tag(item.get("tag"))
                for item in (items or ())[:seeds.LEADERBOARD_LIMIT] if isinstance(item, dict)]
        self.paths = self.paths[1:]
        self.pool.add_leaderboard(tags, path)
        self.leaderboards.append({"path": path, "outcome": outcome,
                                  "candidates": len({tag for tag in tags if tag})})
        self.pending = None
        return True

    def probe(self, limit, stage, *, manual=False, diagnostic=False):
        if self.frontier.work.limited or self.client.halted():
            return None
        if self.pending and "path" in self.pending:
            if not self._leaderboard(self.pending["path"]):
                return None
        if self.pending is None:
            if manual:
                if not self.frontier:
                    return None
                tag = self.frontier.pop()
                if tag is None:
                    return None
                source = "manual"
            else:
                tag = self.choose(explore=len(self.probes) % 4 == 3)
                # Give leaderboards a chance even when many historical hints remain.
                while self.requests < limit and (tag is None or self.requests == 4):
                    if not self.paths:
                        break
                    if not self._leaderboard(self.paths[0]):
                        return None
                    tag = self.choose()
                if tag is None or self.requests >= limit:
                    return None
                source = self.pool.sources[tag]
            if not manual:
                self.frontier.start(tag)
            self.pending = {"tag": tag, "source": source, "stage": stage}
            self.requests += 1
        tag = self.pending["tag"]
        outcome, battles = _probe_request(
            self.client, lambda session: self.client.fetch(tag, session, attempts=1)
        )
        self.client.record_player(outcome, tag)
        if (outcome == "cancelled" or self.client.remaining() == 0
                or self.client.unavailable.is_set() and not self._give_up()
                or outcome == "authentication_failed" and not diagnostic):
            return None
        return {**self.pending, "outcome": outcome}, battles

    def finish(self, probe):
        self.probes.append(probe)
        self.pending = None


class CrawlProgress:
    def __init__(self, selection, pool, frontier, target, automatic, expand=True):
        self.selection = selection
        self.expand = expand
        self.pool = pool
        self.frontier = frontier
        self.target = target
        self.automatic = automatic
        self.work = frontier.work
        self.rejected = Counter()
        self.selection_rejections = Counter()
        self.coverage = population.PopulationCoverage()
        self.unlimited = self.work.max_bytes is not None and math.isinf(target)
        self.frontier_changes = {}
        self.player_battles = []
        self.completed = []
        self.fetch_problems = []
        self.dry = self.last_reseed = 0
        self.start_yield = {}
        self.startup_done = False
        self.player_sightings = 0

    def stopped(self):
        return (self.work.limited or self.work.count >= self.target
                or self.automatic and not self.unlimited and self.dry >= DRY_LIMIT)

    def discover(self, tag, relevant, league):
        was_relevant, last_league = self.frontier_changes.get(tag, (False, None))
        self.frontier_changes[tag] = (relevant or was_relevant, league if league is not None else last_league)

    def apply_players(self):
        players.save_battle_facts(self.work.db, self.player_battles)
        for tag, outcome, time in (*self.completed, *self.fetch_problems):
            problem = None if outcome in HEALTHY_LOGS else "invalid" if outcome == "bad_tag" else "failed"
            time = players.fetch_time(time)
            self.work.db.execute(players.FETCH_UPSERT,
                                 (_tag_key(tag), time if problem is None else None, problem, time))

    def flush(self):
        if not (self.completed or self.fetch_problems):
            return
        self.work.commit(self.apply_players)
        self.player_sightings += len(self.player_battles)
        for tag, outcome, _ in self.completed:
            self.frontier.complete(tag, outcome)
        if isinstance(self.frontier, PlayerFrontier):
            if self.player_battles:
                self.frontier.empty.clear()
                self.frontier.learn_leagues(self.player_battles)
        else:
            with self.work.store._write():
                for tag, (relevant, league) in self.frontier_changes.items():
                    self.frontier.discover(tag, relevant, league)
        self.frontier_changes.clear()
        self.player_battles.clear()
        self.completed.clear()
        self.fetch_problems.clear()

    def record_log(self, result, outcome):
        if result["sightings"]:
            self.dry = self.last_reseed = 0
        elif outcome in HEALTHY_LOGS:
            self.dry += 1

    def keep(self, observation, fields):
        seen, new = self.work.stage(observation)
        if seen:
            self.coverage.record(fields)
        return seen, new

    def see_players(self, battle, identity):
        if not isinstance(battle, dict):
            return
        try:
            seen_at = _microseconds(population._timestamp(_battle_timestamp(battle.get("battleTime"))))
        except ValueError:
            seen_at = None
        battle_type = battle.get("type")
        mode = population.MODES.get(battle_type) if identity and isinstance(battle_type, str) else None
        league = population._number(battle.get("leagueNumber"), 1)
        arena = population._object(battle.get("arena")).get("name")
        for side in ("team", "opponent"):
            participants = battle.get(side)
            if not isinstance(participants, list):
                continue
            for participant in participants:
                tag = seeds.player_tag(participant.get("tag")) if isinstance(participant, dict) else None
                if tag:
                    self.player_battles.append(
                        players.battle_facts(_tag_key(tag), participant, seen_at, mode, league, arena)
                    )

    def consume(self, owner, outcome, battles, *, diagnostic=False):
        coverage = population.PopulationCoverage()
        collected_at = utc_now()
        accepted, sightings, eligible, sample = 0, 0, 0, 0
        latest_activity = ""
        eligible_ids = set()
        rejection_counts = Counter()
        log = _log_span(battles)
        for battle in battles or ():
            try:
                identity = _identity(battle)
            except ValueError:
                self.see_players(battle, None)
                if self.work.count < self.target:
                    self.rejected["malformed_battle"] += 1
                continue
            self.see_players(battle, identity)
            if identity is None:
                if self.work.count < self.target:
                    self.rejected["battle_format"] += 1
                try:
                    latest_activity = max(latest_activity, _battle_timestamp(battle.get("battleTime")))
                except ValueError:
                    pass
                continue
            tag, opposing_tag, observation_id, battle_time = identity
            latest_activity = max(latest_activity, battle_time)
            own_fields = population.BattleFields({
                "battle_type": battle["type"], "arena": battle.get("arena"),
                "battle_time": battle_time, "player": battle["team"][0],
                "league_number": battle.get("leagueNumber"),
            })
            coverage.record(own_fields)
            sample += 1
            full = self.work.count >= self.target
            if not full and not diagnostic and self.expand:
                self.discover(tag, not self.automatic, own_fields.battle_league)
            try:
                observation = build_observation(
                    battle, observation_id, tag, opposing_tag, battle_time, collected_at, log
                )
            except ValueError as error:
                if not full:
                    self.rejected[str(error)] += 1
                continue
            fields = population.BattleFields(observation)
            reason = self.selection.rejection(fields)
            self.pool.discover(tag, fields, battle_time)
            if reason:
                rejection_counts[reason] += 1
                if not full:
                    self.selection_rejections[reason] += 1
                continue
            if observation_id not in eligible_ids:
                eligible_ids.add(observation_id)
                eligible += 1
            if full or diagnostic:
                continue
            if self.expand:
                self.discover(tag, True, fields.battle_league)
            seen, new = self.keep(observation, fields)
            sightings += seen
            accepted += new

        if not diagnostic:
            owner_sightings, owner_new = self._keep_owner_decks(battles, collected_at, log)
            sightings += owner_sightings
            accepted += owner_new
        report = coverage.report()
        self.pool.record(owner, outcome, report, sample, eligible, latest_activity)
        self.completed.append((owner, outcome, collected_at))
        return {"sample": sample, "eligible": eligible, "accepted": accepted,
                "sightings": sightings, "selection_rejections": dict(rejection_counts),
                "owner_coverage": report}

    def _keep_owner_decks(self, battles, collected_at, log):
        """Apply the population filters to the log owner's perspective too."""
        sightings, accepted = 0, 0
        for battle in battles or ():
            if self.work.count >= self.target:
                break
            try:
                identity = _identity(battle)
                if identity is None or not identity[1] or battle["team"][0].get("cards") is None:
                    continue
                opposing_tag, tag, _, battle_time = identity
                observation_id = f"{tag}_{battle['battleTime']}"
                observation = build_observation(battle, observation_id, tag, opposing_tag,
                                                battle_time, collected_at, log, side="owner")
            except ValueError:
                continue
            fields = population.BattleFields(observation)
            if self.selection.rejection(fields):
                continue
            seen, new = self.keep(observation, fields)
            sightings += seen
            accepted += new
        return sightings, accepted

    def crawl(self, client, discovery, starting_tags, max_workers, print_every, diagnostic):
        started = time.monotonic()
        saved_at = started

        def flush(timed=False):
            nonlocal saved_at
            if timed and time.monotonic() - saved_at < COMMIT_INTERVAL_S:
                return
            self.fetch_problems.extend(client.take_fetch_problems())
            self.flush()
            saved_at = time.monotonic()

        def probe(limit, stage):
            result = discovery.probe(limit, stage, manual=diagnostic and not self.automatic,
                                     diagnostic=diagnostic)
            if result is None:
                return None
            report, battles = result
            report.update(self.consume(report["tag"], report["outcome"], battles,
                                       diagnostic=diagnostic))
            if stage != "startup":
                self.record_log(report, report["outcome"])
            discovery.finish(report)
            flush()
            return report

        if not self.startup_done and (diagnostic or self.automatic and not self.frontier):
            eligible = 0
            while not self.stopped() and eligible < STARTING_PLAYERS:
                if isinstance(self.frontier, PlayerFrontier) and self.frontier and not discovery.pending:
                    break
                report = probe(STARTUP_REQUESTS, "startup")
                if report is None:
                    break
                if report["eligible"]:
                    eligible += 1
                    if self.automatic:
                        starting_tags.append(report["tag"])
            if client.halted():
                flush()
                return
        self.startup_done = True
        if diagnostic or self.stopped() or client.halted():
            client.stop()
            return

        def replenish():
            if self.stopped():
                return False
            if self.automatic:
                self.last_reseed = self.dry
                while discovery.requests < DISCOVERY_REQUESTS or discovery.pending:
                    if probe(DISCOVERY_REQUESTS, "reseed") is None:
                        break
                    if self.frontier or self.stopped():
                        break
            return not self.stopped()

        manual_starts = set() if self.automatic else set(starting_tags)
        initial = self.work.count
        printed_at = started
        next_progress = (initial // print_every + 1) * print_every if print_every else 0
        try:
            with closing(_battle_logs(self.frontier, client, max_workers, replenish, flush)) as logs:
                for tag, outcome, battles in logs:
                    result = self.consume(tag, outcome, battles)
                    if tag in manual_starts:
                        self.start_yield[tag] = {"outcome": outcome, **result}
                    self.record_log(result, outcome)
                    if len(self.completed) >= COMMIT_LOGS or self.stopped():
                        flush()
                    else:
                        flush(timed=True)
                    if self.stopped():
                        client.stop()
                    elif self.automatic and self.dry - self.last_reseed >= RESEED_INTERVAL:
                        replenish()
                        if self.stopped():
                            client.stop()
                    if (print_every and self.work.count >= next_progress
                            and time.monotonic() - printed_at >= PROGRESS_INTERVAL_S):
                        printed_at = time.monotonic()
                        elapsed = max(time.monotonic() - started, 0.001)
                        print(f"{self.work.accepted:,} new decks, "
                              f"{self.work.sightings - self.work.saved:,} known, "
                              f"{(self.work.count - initial) / elapsed:,.1f}/s, "
                              f"{client.concurrency.limit} parallel", file=sys.stderr, flush=True)
                        next_progress = (self.work.count // print_every + 1) * print_every
        finally:
            flush()


def crawl(seed, target, arena=None, max_workers=8, max_time=None, print_every=500, *,
          selection=None, diagnostic=False):
    """Run an isolated crawl for diagnostics and callers that need in-memory results."""
    selection = selection if selection is not None else population.Population(
        arenas=(arena,) if arena else (),
    )
    with BattleStore(":memory:") as store:
        work = CrawlState(store, store.create_crawl("isolated"))
        stats, snapshot = _crawl(work, seed, target, max_workers, max_time, print_every,
                                 selection, diagnostic, shared_selection=False)
        return [row.observation for row in store.iter_observations(work.id)], stats, snapshot


def _crawl(work, seed, target, max_workers, max_time, print_every, selection, diagnostic=False,
           leaderboard=None, shared_selection=True):
    started = time.monotonic()
    deadline = None if max_time is None else started + max_time
    # A busy crawl revisits the due indexes, players and recent deck pages.
    work.db.execute("PRAGMA cache_size = -262144")
    work.db.execute("PRAGMA wal_autocheckpoint = 16384")
    supplied = [seed] if isinstance(seed, str) else list(seed or ())
    tags = list(dict.fromkeys(seeds.player_tag(tag) for tag in supplied))
    fixed = leaderboard is not None
    automatic = not supplied and not fixed
    shared = shared_selection and automatic and not work.count_sightings and not diagnostic
    starting_tags = [tag for tag in tags if tag]
    frontier = (PlayerFrontier(work, selection) if shared else
                Frontier(work, leaderboard if fixed else starting_tags, manual=starting_tags))
    pool = seeds.SeedPool(selection, utc_now())
    if not shared:
        frontier.focus = frozenset(selection.leagues)
        frontier.reserve = pool.reserve if automatic else None
    progress = CrawlProgress(selection, pool, frontier, target, automatic, expand=not fixed and not shared)
    discovery = SeedDiscovery(pool, frontier, None)
    client = snapshot = None
    player_outcomes = Counter()
    api_errors = Counter()
    requests_made = retries = 0
    catalogue = {"status": "not_checked", "snapshot_id": None}
    status = "target_reached"

    try:
        if work.limited:
            status = "size_limit"
        elif deadline is not None and time.monotonic() >= deadline:
            status = "timeout"
        elif None in tags:
            player_outcomes["bad_tag"] += 1
            status = "api_failure"
        elif target > work.count:
            while True:
                try:
                    key = get_api_key()
                    if not key:
                        raise RuntimeError("no API key")
                except RuntimeError:
                    api_errors["missing_credentials"] += 1
                    status = "api_failure"
                else:
                    headers = {"Authorization": f"Bearer {key}"}
                    client = BattleLogClient(deadline, headers, max_workers,
                                             pause_on_failure=math.isinf(target) or shared)
                    discovery.client = client
                    try:
                        if catalogue["status"] == "not_checked":
                            remaining = client.remaining()
                            timeout = 5 if remaining is None else min(5, remaining / 2)
                            snapshot, catalogue = refresh_catalogue(headers, timeout=timeout)
                            if catalogue["status"] != "fresh":
                                print(f"Warning: catalogue {catalogue['status']} ({catalogue['error']})",
                                      file=sys.stderr)
                        with _drain_on_interrupt(client):
                            progress.crawl(client, discovery, starting_tags, max_workers, print_every, diagnostic)
                    finally:
                        client.stop()
                        progress.fetch_problems.extend(client.take_fetch_problems())
                        progress.flush()
                        requests_made += client.requests
                        retries += client.retries
                        api_errors.update(client.errors)
                        player_outcomes.update(client.player_outcomes)
                    healthy = HEALTHY_LOGS | ({"bad_tag"} if automatic or fixed else set())
                    if client.interrupted.is_set():
                        status = "interrupted"
                    elif work.limited:
                        status = "size_limit"
                    elif work.count >= target or diagnostic and any(
                        probe["eligible"] for probe in discovery.probes
                    ):
                        status = "target_reached"
                    elif client.remaining() == 0:
                        status = "timeout"
                    elif client.halted() or client.player_outcomes.keys() - healthy:
                        status = "api_failure"
                    else:
                        status = "exhausted"
                pool.save()
                if not math.isinf(target) or status not in {"api_failure", "exhausted"}:
                    break
                message = "API unavailable; retrying" if status == "api_failure" else "No players due; waiting"
                print(f"{message} in {RETRY_WAIT_S}s", file=sys.stderr, flush=True)
                time.sleep(RETRY_WAIT_S)
                pending = frontier.pending.copy()
                if discovery.pending and "tag" in discovery.pending:
                    pending.pop(discovery.pending["tag"], None)
                for tag in pending:
                    frontier.pending.pop(tag)
                outage = client is not None and client.halted() and not (client.player_outcomes.keys() & HEALTHY_LOGS)
                if shared:
                    frontier.empty.clear()
                if status == "exhausted" or outage and (
                    not shared or not discovery.pending and not frontier
                ):
                    for tag in frontier.failed:
                        pending.setdefault(tag, (True, None))
                    frontier.failed.clear()
                    frontier.failed.update(probe["tag"] for probe in discovery.probes if "pauses" in probe)
                if not shared:
                    if status == "exhausted":
                        for tag in tuple(frontier.fetched):
                            if not frontier.blocked(tag):
                                frontier.fetched.remove(tag)
                                pending.setdefault(tag, (True, None))
                    for tag, (relevant, league) in pending.items():
                        frontier.discover(tag, relevant, league)
                    for queue in frontier.queues.values():
                        ordered = {tag: None for tag in pending if tag in queue}
                        ordered.update(queue)
                        queue.clear()
                        queue.update(ordered)
                if not discovery.pending:
                    discovery.reset_budget()
    except KeyboardInterrupt:
        status = "interrupted"
        pool.save()

    fetched = player_outcomes["fetched"] + player_outcomes["empty_log"]
    rejected = progress.rejected + progress.selection_rejections
    selected = progress.coverage.report()
    probes = discovery.probes
    leaderboards = discovery.leaderboards
    discovery_requests = discovery.requests
    credentials = "unverified"
    if "missing_credentials" in api_errors or "authentication_failed" in api_errors:
        credentials = "missing" if "missing_credentials" in api_errors else "rejected"
    elif fetched or catalogue["status"] == "fresh" or any(
        item["outcome"] in {"fetched", "empty_log"} for item in leaderboards
    ):
        credentials = "accepted"
    seed_report = {
        "mode": "leaderboard" if fixed else "automatic" if automatic else "manual",
        "leaderboard_players": len(leaderboard) if fixed else None,
        "starting_tags": starting_tags if automatic else [
            tag for tag in starting_tags if frontier.attempted(tag)
        ],
        "requested_tags": supplied,
        "manual_start_yield": progress.start_yield,
        "probes": probes,
        "leaderboards": leaderboards,
        "discovery_requests": discovery_requests,
        "discovery_request_limit": DISCOVERY_REQUESTS if automatic else None,
        "known_candidates": len(pool.sources),
        "untried_candidates": sum(not frontier.attempted(tag) for tag in pool.sources) if automatic else 0,
        "dry_logs": progress.dry,
        "dry_log_limit": DRY_LIMIT if automatic else None,
        "warnings": pool.warnings,
    }
    if status == "exhausted":
        if progress.dry >= DRY_LIMIT and automatic:
            seed_report["exhaustion_reason"] = "dry_log_limit"
        elif automatic and discovery_requests >= DISCOVERY_REQUESTS:
            seed_report["exhaustion_reason"] = "discovery_request_limit"
        else:
            seed_report["exhaustion_reason"] = "no_suitable_logs" if diagnostic else "frontier_empty"
    stats = {
        "status": status,
        "accepted": work.saved,
        "new_decks": work.saved,
        "known_decks": work.sightings - work.saved,
        "sightings": work.sightings,
        "elapsed_s": round(time.monotonic() - started, 3),
        "player_sightings": progress.player_sightings,
        "players_discovered": None if shared else frontier.discovered,
        "players_fetched": fetched,
        "players_failed": sum(player_outcomes.values()) - fetched,
        "players_queued": len(frontier),
        "players_pending": len(frontier.pending),
        "player_outcomes": dict(player_outcomes),
        "requests": requests_made,
        "retries": retries,
        "api_errors": api_errors,
        "credentials": credentials,
        "seed_discovery": seed_report,
        "battles_rejected": sum(rejected.values()),
        "rejection_reasons": dict(rejected),
        "selection_rejections": dict(progress.selection_rejections),
        "population_filters": selection.settings,
        "population_coverage": selected,
        "top_arenas": Counter(selected["arenas"]).most_common(8),
        "source_schema": SOURCE_SCHEMA,
        "catalogue": catalogue,
    }
    work.stats = stats
    return stats, snapshot


def _nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def _positive_int(value):
    number = _nonnegative_int(value)
    if number == 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def _duration(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be a finite, nonnegative duration")
    return number


def _positive_gb(value):
    size = float(value)
    if not math.isfinite(size) or size <= 0 or not math.isfinite(size * 10**9):
        raise argparse.ArgumentTypeError("must be a positive finite size")
    return size


def add_arguments(ap):
    ap.add_argument("--name", help="name for this crawl (default: generated)")
    ap.add_argument("--target", type=_nonnegative_int,
                    help="new decks to save (default: 50000, or unlimited with --max-store-gb)")
    ap.add_argument("--max-store-gb", type=_positive_gb,
                    help="stop after the shared store passes this size in decimal GB")
    add_seed_arguments(ap)
    ap.add_argument("--workers", type=_positive_int, help="most parallel log requests; a crawl starts at "
                         f"{STARTING_CONCURRENCY} and adapts (default: {DEFAULT_WORKERS})")
    ap.add_argument("--leaderboard", choices=LEADERBOARD_SCOPES,
                    help="read only Path of Legends leaderboard players' logs, never their opponents': "
                         "the global top 1000, or that plus every country's top 1000")


def add_seed_arguments(ap):
    ap.add_argument("--seed", action="append",
                    help="manual starting player tag (repeatable, disables automatic seeding)")
    ap.add_argument("--max-time", type=_duration, default=None, help="wall-clock crawl cap (s)")
    population.add_arguments(ap)


def main():
    if sys.argv[1:2] == ["diagnose"]:
        ap = argparse.ArgumentParser(allow_abbrev=False, description="Check credentials, catalogue and candidate logs")
        add_seed_arguments(ap)
        return diagnose(ap.parse_args(sys.argv[2:]))
    ap = argparse.ArgumentParser(allow_abbrev=False, description="Collect Clash Royale decks from recent battle logs")
    ap.epilog = "Use %(prog)s diagnose to check credentials and seeds without writing to the shared store."
    add_arguments(ap)
    return run(ap.parse_args())


def _selection(args):
    try:
        return population.Population.from_args(args)
    except (ValueError, OverflowError) as error:
        print(json.dumps({"status": "invalid_filters", "error": str(error), "saved": 0}))


def diagnose(args):
    selection = _selection(args)
    if selection is None:
        return EXIT_CODES["invalid_filters"]
    _, stats, _ = crawl(args.seed, 1, selection=selection, max_time=args.max_time, diagnostic=True)
    if stats["status"] == "target_reached":
        stats["status"] = "ready"
        code = 0
    else:
        code = EXIT_CODES[stats["status"]]
    print(json.dumps(population.printable(stats), indent=2))
    return code


def _start_options(args, selection):
    leaderboard = None
    if args.leaderboard:
        if args.seed:
            raise ValueError("--leaderboard cannot be combined with --seed")
        leaderboard = {"scope": args.leaderboard}
    target = args.target if args.target is not None else (None if args.max_store_gb else 50000)
    return {
        "seed": args.seed, "target": target, "workers": args.workers or DEFAULT_WORKERS,
        "max_time": args.max_time, "max_store_gb": args.max_store_gb,
        "selection": selection.settings, "leaderboard": leaderboard,
        "source_schema": SOURCE_SCHEMA,
    }


def _crawl_named(work, config, selection):
    target = math.inf if config["target"] is None else config["target"]
    leaderboard = config["leaderboard"]
    tags = None
    status, error = None, None
    try:
        while leaderboard and not work.limited and target > work.count:
            try:
                headers = {"Authorization": f"Bearer {get_api_key()}"}
                tags = leaderboard_players(leaderboard["scope"], headers)
                if not tags:
                    raise ValueError("the leaderboards listed no players")
                break
            except (RuntimeError, ValueError, requests.RequestException) as exc:
                if not math.isinf(target):
                    status, error = "api_failure", str(exc)
                    break
                print(f"Leaderboard unavailable; retrying in {RETRY_WAIT_S}s", file=sys.stderr)
                time.sleep(RETRY_WAIT_S)
                work.check_size()
        if status is None:
            stats, _ = _crawl(work, config["seed"], target, config["workers"], config["max_time"],
                              500, selection, leaderboard=tags)
            return stats
    except KeyboardInterrupt:
        status = "interrupted"
    return {**work.stats, "status": status, "accepted": work.saved, "new_decks": work.saved,
            "sightings": work.sightings, "known_decks": work.sightings - work.saved,
            **({"error": error} if error else {})}


def run(args, *, store_path=None, discard_empty=False):
    store_path = STORE_PATH if store_path is None else store_path
    name = args.name
    if name is None:
        name = f"crawl-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
    stats = {"status": "output_error", "crawl": name}
    try:
        if not name.strip():
            raise ValueError("crawl name must not be blank")
        selection = _selection(args)
        if selection is None:
            return EXIT_CODES["invalid_filters"]
        config = _start_options(args, selection)
        if config["target"] is None and config["max_time"] is not None:
            raise ValueError("--max-time requires --target when using --max-store-gb")
        with crawl_lock(store_path), BattleStore(store_path) as store:
            db = store._db
            now = utc_now()
            with store._write():
                close_abandoned_crawls(store, now)
                name = available_name(store, name)
                crawl_id = store.create_crawl(name, settings=config, filters=selection.settings,
                                              started_at=now)
            print(f"Crawl {name}", file=sys.stderr, flush=True)
            size = config["max_store_gb"]
            work = CrawlState(store, crawl_id, int(size * 10**9) if size is not None else None)
            try:
                try:
                    stats = _crawl_named(work, config, selection)
                except (OSError, EOFError, ValueError, sqlite3.Error) as error:
                    stats = {**work.stats, "status": "output_error", "error": str(error),
                             "accepted": work.saved, "new_decks": work.saved,
                             "sightings": work.sightings, "known_decks": work.sightings - work.saved}
                stats.update(crawl=name, store_bytes=store.size_bytes)
                work.finish(stats["status"], stats, utc_now())
                if discard_empty and not work.sightings and stats["status"] in {"api_failure", "exhausted"}:
                    db.execute("DELETE FROM crawls WHERE crawl_id = ?", (crawl_id,))
            finally:
                # A reader or another writer can still need the WAL.
                db.execute("PRAGMA busy_timeout = 0")
                db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    except KeyboardInterrupt:
        stats = {"status": "interrupted", "crawl": name}
    except (OSError, EOFError, ValueError, sqlite3.Error) as error:
        stats = {"status": "output_error", "error": str(error), "crawl": name}
    print(json.dumps(population.printable(stats), indent=2))
    return EXIT_CODES[stats["status"]]


if __name__ == "__main__":
    sys.exit(main())
