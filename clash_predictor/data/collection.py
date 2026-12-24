"""Breadth-first battle-log crawl against the Clash Royale API."""

import argparse
import sqlite3
import json
import math
import re
import sys
import time
from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
from queue import Empty, Queue
from statistics import median
from threading import Condition, Event, Lock, Thread, local
from uuid import uuid4

import requests

from clash_predictor.config import API_BASE, EXCLUDED_TAGS, get_api_key
from clash_predictor.data import players, population, seeds
from clash_predictor.data.battle_store import STORE_PATH, BattleStore, _microseconds, _tag_key, _untag_key
from clash_predictor.data.catalogue import load_snapshot, refresh_catalogue, utc_now
from clash_predictor.data.collection_state import CrawlState, crawl_lock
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
# Counting a queue of millions of players is slow, so progress lines are spaced out.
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
        self.measured = local()

    def measure(self, request):
        counts = self.measured.counts = Counter()
        return (*request(), counts)

    def remaining(self):
        return None if self.deadline is None else max(0, self.deadline - time.monotonic())

    def halted(self):
        return (self.remaining() == 0 or self.authentication_failed.is_set()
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
                if (self.stopped.is_set() or self.authentication_failed.is_set()
                        or self.unavailable.is_set() or remaining == 0):
                    return None
                delay = max(ready_at, self.throttled_until) - time.monotonic()
                if delay <= 0 and self.active >= self.concurrency.limit:
                    self.slot_free.wait(0.25 if remaining is None else min(0.25, remaining))
                    continue
                if delay <= 0:
                    self.active += 1
                    self.requests += 1
                    self.retries += retry
                    if getattr(self.measured, "counts", None) is not None:
                        self.measured.counts["requests"] += 1
                        self.measured.counts["retries"] += retry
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
                    if getattr(self.measured, "counts", None) is not None:
                        self.measured.counts[f"error:{outcome}"] += 1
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

    def record_player(self, outcome, tag):
        with self.lock:
            if outcome != "cancelled" and not self.stopped.is_set() and self.remaining() != 0:
                self.player_outcomes[outcome] += 1
                if outcome not in HEALTHY_LOGS:
                    self.fetch_problems.append((tag, outcome, utc_now()))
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


def _fetch_logs(client, jobs, results):
    # A worker owns its session. The caller can return at the deadline even if
    # a request is stuck in a network operation that requests cannot cancel.
    with requests.Session() as session:
        while not client.stopped.is_set():
            tag = jobs.get()
            if tag is None:
                break
            try:
                outcome, battles, counts = client.measure(lambda: client.fetch(tag, session))
            except Exception as error:
                results.put((tag, error, None, None))
            else:
                client.record_player(outcome, tag)
                results.put((tag, outcome, battles, counts))


def _battle_logs(frontier, client, max_workers, refill, flush):
    """Yield logs as they arrive while others are still downloading.

    Order is only predictable with one worker. Waiting for the oldest request would
    let a single log in a long retry stop the whole crawl.
    """
    jobs, results = Queue(), Queue()
    workers = [
        Thread(target=_fetch_logs, args=(client, jobs, results), daemon=True)
        for _ in range(max_workers)
    ]
    for worker in workers:
        worker.start()
    in_flight = 0

    def dispatch(tag):
        nonlocal in_flight
        in_flight += 1
        jobs.put(tag)

    try:
        for tag in frontier.pending():
            dispatch(tag)
        while not client.halted():
            while in_flight < client.window():
                # Logs still in flight may refill an empty frontier without a reseed.
                if in_flight and not frontier:
                    flush(needs_frontier=True)
                    if not frontier:
                        break
                if not refill() or client.halted():
                    return
                tag = frontier.pop()
                if tag is None:
                    break
                if frontier.work.limited:
                    return
                dispatch(tag)
            if not in_flight:
                flush()
                if frontier and not client.halted():
                    continue
                return
            remaining = client.remaining()
            try:
                result = results.get(timeout=0.25 if remaining is None else min(0.25, remaining))
            except Empty:
                flush(timed=True)
                continue
            if client.halted():
                return
            in_flight -= 1
            if isinstance(result[1], Exception):
                raise result[1]
            yield result
    finally:
        client.stop()
        for _ in workers:
            jobs.put(None)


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
    """Players to crawl, queued in lanes by the Ranked league they were last seen in.

    Pops rotate across lanes, so a sparse league keeps its share of logs instead of
    waiting behind a crowded one. Lane None holds players never seen in a Ranked
    battle with a league. A league lane refills itself from opponents found in that
    league's battles and, once drained, from ``reserve(league)`` when one is set.
    With ``focus`` set, pops take turns across those leagues' lanes only and fall
    back to the other lanes while every focused lane and its reserve is empty.
    """

    def __init__(self, work, tags):
        self.work = work
        self.db = work.db
        self.id = work.id
        self.reserve = None
        self.focus = frozenset()
        self.lanes = {None, *work.state.get("lanes", ())}
        self.pops = work.state.get("pops", 0)
        self.turn = work.state.get("lane_pops", 0)
        self.position = self.db.execute(
            "SELECT coalesce(max(seq), 0) FROM crawl_players WHERE crawl_id = ?", (self.id,)
        ).fetchone()[0]
        with work.store._write():
            for tag in EXCLUDED_TAGS:
                self.discover(tag, relevant=False)
                self.move(tag, "excluded")
            for tag in tags:
                self.discover(tag, relevant=True)

    def discover(self, tag, relevant, league=None):
        state = "relevant" if relevant else "other"
        key = _tag_key(tag)
        self.db.execute("INSERT INTO players (tag) VALUES (?) ON CONFLICT(tag) DO NOTHING", (key,))
        self.position += 1
        self.db.execute(
            """INSERT INTO crawl_players (crawl_id, seq, tag, state, league)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(crawl_id, tag) DO UPDATE SET
                   league = coalesce(excluded.league, league),
                   seq = CASE WHEN state = 'other' AND excluded.state = 'relevant'
                              THEN excluded.seq ELSE seq END,
                   state = CASE WHEN state = 'other' THEN excluded.state ELSE state END
               WHERE (excluded.league IS NOT NULL AND excluded.league IS NOT league)
                  OR (state = 'other' AND excluded.state = 'relevant')""",
            (self.id, self.position, key, state, league),
        )
        if league is not None:
            self.lanes.add(league)

    def move(self, tag, state):
        self.position += 1
        self.db.execute(
            "UPDATE crawl_players SET seq = ?, state = ? WHERE crawl_id = ? AND tag = ?",
            (self.position, state, self.id, _tag_key(tag)),
        )

    def attempted(self, tag):
        row = self.db.execute(
            "SELECT state FROM crawl_players WHERE crawl_id = ? AND tag = ?", (self.id, _tag_key(tag))
        ).fetchone()
        return (row is not None and row[0] in {"pending", "probe", "done", "excluded", "failed", "invalid"}
                or self.blocked(tag))

    def blocked(self, tag):
        return tag in EXCLUDED_TAGS or self.db.execute(
            "SELECT 1 FROM players WHERE tag = ? AND fetch_problem = 'invalid'", (_tag_key(tag),)
        ).fetchone() is not None

    def complete(self, tag, outcome, fetched_at):
        state = "done" if outcome in HEALTHY_LOGS else "failed"
        if outcome == "bad_tag":
            state = "invalid"
        self.db.execute(
            """UPDATE crawl_players SET state = ?, fetched_at = coalesce(?, fetched_at)
               WHERE crawl_id = ? AND tag = ?""",
            (state, fetched_at if state == "done" else None, self.id, _tag_key(tag)),
        )

    def pending(self):
        tags = [_untag_key(tag) for tag, in self.db.execute(
            """SELECT tag FROM crawl_players INDEXED BY crawl_player_queue
               WHERE crawl_id = ? AND state = 'pending' ORDER BY seq""",
            (self.id,),
        )]
        available = []
        for tag in tags:
            if self.blocked(tag):
                self.move(tag, "excluded" if tag in EXCLUDED_TAGS else "invalid")
            else:
                available.append(tag)
        return available

    def count(self, *states):
        if not states:
            return self.db.execute(
                "SELECT count(*) FROM crawl_players WHERE crawl_id = ? AND state != 'excluded'",
                (self.id,),
            ).fetchone()[0]
        placeholders = ",".join("?" for _ in states)
        return self.db.execute(
            f"SELECT count(*) FROM crawl_players WHERE crawl_id = ? AND state IN ({placeholders})",
            (self.id, *states),
        ).fetchone()[0]

    def recycle(self, before, *, all_failed=False):
        with self.work.store._write():
            if all_failed:
                self.db.execute(
                    "UPDATE crawl_players SET state = 'relevant' WHERE crawl_id = ? AND state = 'failed'",
                    (self.id,),
                )
                return
            if before is None:
                tags = self.db.execute(
                    """SELECT tag FROM crawl_players INDEXED BY crawl_player_queue
                       WHERE crawl_id = ? AND state = 'failed' LIMIT 100""",
                    (self.id,),
                ).fetchall()
            else:
                tags = self.db.execute(
                    """SELECT tag FROM crawl_players WHERE crawl_id = ?
                       AND (state = 'failed' OR state = 'done' AND fetched_at <= ?)
                       ORDER BY fetched_at, seq LIMIT 100""",
                    (self.id, before),
                ).fetchall()
            for tag, in tags:
                self.move(_untag_key(tag), "relevant")
        self.work.check_size()

    def _lane_head(self, lane, states):
        for state in states:
            while row := self.db.execute(
                    # The primary key would scan more rows as the crawl grows.
                    """SELECT tag FROM crawl_players INDEXED BY crawl_player_queue
                       WHERE crawl_id = ? AND state = ? AND league IS ? ORDER BY seq LIMIT 1""",
                    (self.id, state, lane),
            ).fetchone():
                tag = _untag_key(row[0])
                if not self.blocked(tag):
                    return tag
                self.move(tag, "excluded" if tag in EXCLUDED_TAGS else "invalid")
        return None

    def pop(self):
        pops = self.pops + 1
        preferred = "other" if pops % 4 == 0 else "relevant"
        states = (preferred, "other" if preferred == "relevant" else "relevant")
        lanes = sorted(self.lanes | self.focus, key=lambda lane: (lane is not None, lane or 0))
        groups = [lanes]
        if self.focus:
            groups = [[lane for lane in lanes if lane in self.focus],
                      [lane for lane in lanes if lane not in self.focus]]
        turn = self.turn
        for group in groups:
            for offset in range(len(group)):
                lane = group[(turn + offset) % len(group)]
                tag = self._lane_head(lane, states)
                if tag is None and lane is not None and self.reserve is not None:
                    for candidate in self.reserve(lane):
                        self.discover(candidate, relevant=True, league=lane)
                    tag = self._lane_head(lane, states)
                if tag:
                    self.pops = pops
                    self.turn = turn + offset + 1
                    self.move(tag, "pending")
                    self.work.check_size()
                    return tag

    def __bool__(self):
        return self.db.execute(
            "SELECT 1 FROM crawl_players WHERE crawl_id = ? AND state IN ('relevant', 'other') LIMIT 1",
            (self.id,),
        ).fetchone() is not None

    def __len__(self):
        return self.count("relevant", "other")


def _probe_request(client, request):
    def fetch():
        with requests.Session() as session:
            return client.measure(lambda: request(session))

    remaining = client.remaining()
    if remaining is None:
        return fetch()
    if remaining == 0:
        return "cancelled", None, Counter()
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
    return "cancelled", None, Counter()


class SeedDiscovery:
    def __init__(self, pool, frontier, client, checkpoint, saved):
        self.pool = pool
        self.frontier = frontier
        self.client = client
        self.checkpoint = checkpoint
        self.paths = seeds.leaderboard_paths(pool.selection)
        self.leaderboards = saved.get("leaderboards", [])
        self.probes = saved.get("probes", [])
        self.requests = saved.get("requests", 0)
        self.pending = saved.get("pending")

    def state(self):
        return {"leaderboards": self.leaderboards, "probes": self.probes,
                "requests": self.requests, "pending": self.pending}

    def choose(self, *, explore=False):
        attempted = {tag for tag in self.pool.sources if self.frontier.attempted(tag)}
        attempted.update(probe["tag"] for probe in self.probes if "pauses" in probe)
        return self.pool.choose(attempted, explore=explore)

    def _give_up(self):
        """Count a pause against the pending request; True once it has had its share."""
        if not self.client.unavailable.is_set() or self.client.authentication_failed.is_set():
            return False
        self.pending["pauses"] = self.pending.get("pauses", 0) + 1
        self.checkpoint()
        return self.pending["pauses"] >= SEED_PAUSES

    def _leaderboard(self, path):
        if self.pending is None:
            self.pending = {"path": path}
            self.requests += 1
            self.checkpoint()
        outcome, items, counts = _probe_request(
            self.client, lambda session: self.client.leaderboard(path, session)
        )
        if outcome == "cancelled" or self.client.halted() and not self._give_up():
            return False
        tags = [seeds.player_tag(item.get("tag"))
                for item in (items or ())[:seeds.LEADERBOARD_LIMIT] if isinstance(item, dict)]
        self.pool.add_leaderboard(tags, path)
        self.leaderboards.append({"path": path, "outcome": outcome,
                                  "candidates": len({tag for tag in tags if tag})})
        self.pending = None
        self.checkpoint(counts)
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
                source = "manual"
            else:
                tag = self.choose(explore=len(self.probes) % 4 == 3)
                # Give leaderboards a chance even when many historical hints remain.
                while self.requests < limit and (tag is None or self.requests == 4):
                    if len(self.leaderboards) >= len(self.paths):
                        break
                    if not self._leaderboard(self.paths[len(self.leaderboards)]):
                        return None
                    tag = self.choose()
                if tag is None or self.requests >= limit:
                    return None
                source = self.pool.sources[tag]
            self.pending = {"tag": tag, "source": source, "stage": stage}
            self.requests += 1
            self.checkpoint()
        tag = self.pending["tag"]
        if self.frontier.blocked(tag):
            self.frontier.move(tag, "excluded" if tag in EXCLUDED_TAGS else "invalid")
            self.pending = None
            self.checkpoint()
            return None
        outcome, battles, counts = _probe_request(
            self.client, lambda session: self.client.fetch(tag, session, attempts=1)
        )
        self.client.record_player(outcome, tag)
        if (outcome == "cancelled" or self.client.remaining() == 0
                or self.client.unavailable.is_set() and not self._give_up()
                or outcome == "authentication_failed" and not diagnostic):
            return None
        return {**self.pending, "outcome": outcome}, battles, counts

    def finish(self, probe, counts):
        self.probes.append(probe)
        self.pending = None
        self.checkpoint(counts, probe["outcome"])


class CrawlProgress:
    def __init__(self, selection, pool, frontier, target, automatic, saved, expand=True):
        self.selection = selection
        self.expand = expand
        self.pool = pool
        self.frontier = frontier
        self.target = target
        self.automatic = automatic
        self.work = frontier.work
        self.rejected = Counter(saved.get("rejected"))
        self.selection_rejections = Counter(saved.get("selection_rejections"))
        self.coverage = population.PopulationCoverage(saved.get("coverage"))
        self.unlimited = self.work.max_bytes is not None and math.isinf(target)
        self.frontier_changes = {}
        self.player_battles = []
        self.completed = []
        self.fetch_problems = []
        self.dry = saved.get("dry", 0)
        self.last_reseed = saved.get("last_reseed", 0)
        self.start_yield = saved.get("start_yield", {})
        self.startup_done = saved.get("startup_done", False)

    def state(self):
        return {"rejected": self.rejected, "selection_rejections": self.selection_rejections,
                "coverage": self.coverage.report(), "dry": self.dry,
                "last_reseed": self.last_reseed, "start_yield": self.start_yield,
                "startup_done": self.startup_done}

    def stopped(self):
        return (self.work.limited or self.work.count >= self.target
                or self.automatic and not self.unlimited and self.dry >= DRY_LIMIT)

    def discover(self, tag, relevant, league):
        was_relevant, last_league = self.frontier_changes.get(tag, (False, None))
        self.frontier_changes[tag] = (relevant or was_relevant, league if league is not None else last_league)

    def apply_frontier(self, pending_probe):
        if pending_probe and "tag" in pending_probe:
            tag = pending_probe["tag"]
            self.frontier.discover(tag, relevant=True, league=None)
            self.frontier.move(tag, "probe")
        for tag, (relevant, league) in self.frontier_changes.items():
            self.frontier.discover(tag, relevant, league)
        self.work.db.executemany(players.BATTLE_UPSERT, self.player_battles)
        for tag, outcome, time in self.completed:
            self.frontier.complete(tag, outcome, time)

        # A terminal API error can halt collection before the result reaches
        # consume(). Preserve the problem without advancing that crawl's queue.
        for tag, outcome, time in (*self.completed, *self.fetch_problems):
            problem = None if outcome in HEALTHY_LOGS else "invalid" if outcome == "bad_tag" else "failed"
            time = players.fetch_time(time)
            self.work.db.execute(players.FETCH_UPSERT,
                                 (_tag_key(tag), time if problem is None else None, problem, time))

    def flush(self, pending_probe):
        self.work.commit(lambda: self.apply_frontier(pending_probe))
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

    def crawl(self, client, discovery, starting_tags, max_workers, print_every, diagnostic,
              checkpoint):
        started = time.monotonic()
        if (self.automatic or diagnostic) and not self.startup_done:
            while not self.stopped() and (
                not self.automatic or len(starting_tags) < STARTING_PLAYERS
            ):
                if discovery.requests >= STARTUP_REQUESTS and not discovery.pending:
                    break
                result = discovery.probe(STARTUP_REQUESTS, "startup", manual=not self.automatic,
                                         diagnostic=diagnostic)
                if result is None:
                    break
                probe, battles, counts = result
                probe.update(self.consume(probe["tag"], probe["outcome"], battles,
                                          diagnostic=diagnostic))
                if self.automatic and probe["eligible"]:
                    starting_tags.append(probe["tag"])
                discovery.finish(probe, counts)
            if client.halted():
                return
            self.startup_done = True
            checkpoint()
        if diagnostic or self.stopped():
            client.stop()
            return

        # Between logs every change is consistent, so an interrupt can keep it.
        between_logs = True

        def replenish():
            nonlocal between_logs
            if not self.frontier or self.stopped():
                checkpoint(flush_pending=True)
            if self.stopped():
                return False
            if self.automatic:
                due = self.dry - self.last_reseed >= RESEED_INTERVAL
                if due or not self.frontier or discovery.pending:
                    self.last_reseed = self.dry
                    between_logs = False
                    while discovery.requests < DISCOVERY_REQUESTS or discovery.pending:
                        result = discovery.probe(DISCOVERY_REQUESTS, "reseed")
                        if result is None:
                            break
                        probe, battles, counts = result
                        probe.update(self.consume(probe["tag"], probe["outcome"], battles))
                        self.record_log(probe, probe["outcome"])
                        discovery.finish(probe, counts)
                        if self.frontier or self.stopped():
                            break
                    between_logs = True
            return not self.stopped()

        def flush(timed=False, needs_frontier=False):
            if not needs_frontier or self.frontier_changes:
                checkpoint(flush_pending=True, timed=timed)

        manual_starts = set() if self.automatic else set(starting_tags)
        initial = self.work.count
        printed_at = started
        next_progress = (initial // print_every + 1) * print_every if print_every else 0
        try:
            with closing(_battle_logs(
                self.frontier, client, max_workers, replenish, flush,
            )) as logs:
                for tag, outcome, battles, counts in logs:
                    between_logs = False
                    result = self.consume(tag, outcome, battles)
                    if tag in manual_starts:
                        self.start_yield[tag] = {"outcome": outcome, **result}
                    self.record_log(result, outcome)
                    checkpoint(counts, outcome, batch=not self.stopped())
                    between_logs = True
                    if (print_every and self.work.count >= next_progress
                            and time.monotonic() - printed_at >= PROGRESS_INTERVAL_S):
                        printed_at = time.monotonic()
                        elapsed = max(time.monotonic() - started, 0.001)
                        print(f"{self.work.accepted:,} new decks, "
                              f"{self.work.sightings - self.work.saved:,} known, "
                              f"{(self.work.count - initial) / elapsed:,.1f}/s, "
                              f"{len(self.frontier):,} queued, "
                              f"{client.concurrency.limit} parallel", file=sys.stderr, flush=True)
                        next_progress = (self.work.count // print_every + 1) * print_every
                    if self.stopped():
                        break
        except KeyboardInterrupt:
            if between_logs:
                checkpoint()
            raise
        checkpoint()


def crawl(seed, target, arena=None, max_workers=8, max_time=None, print_every=500, *,
          selection=None, diagnostic=False):
    """Run an isolated crawl for diagnostics and callers that need in-memory results."""
    selection = selection if selection is not None else population.Population(
        arenas=(arena,) if arena else (),
    )
    with BattleStore(":memory:") as store:
        work = CrawlState(store, store.create_crawl("isolated"))
        stats, snapshot = _crawl(work, seed, target, max_workers, max_time, print_every,
                                 selection, diagnostic)
        return [row.observation for row in store.iter_observations(work.id)], stats, snapshot


def _crawl(work, seed, target, max_workers, max_time, print_every, selection, diagnostic=False,
           leaderboard=None, retry_exhausted=False):
    started = time.monotonic()
    deadline = None if max_time is None else started + max_time
    supplied = [seed] if isinstance(seed, str) else list(seed or ())
    tags = list(dict.fromkeys(seeds.player_tag(tag) for tag in supplied))
    # A leaderboard crawl reads only the listed players' logs and never follows opponents.
    fixed = leaderboard is not None
    automatic = not supplied and not fixed
    saved = work.state.get("checkpoint", {})
    starting_tags = saved.get("starting_tags", [tag for tag in tags if tag])
    frontier = Frontier(work, () if saved else (leaderboard if fixed else starting_tags))
    frontier.focus = frozenset(selection.leagues) if selection is not None else frozenset()
    pool = seeds.SeedPool(selection, saved.get("pool_now") or utc_now())
    if saved:
        pool.entries = saved["pool_entries"]
        pool.sources = saved["pool_sources"]
        pool.hints = {tag: set(arenas) for tag, arenas in saved["pool_hints"].items()}
        pool.warnings = saved["pool_warnings"]
        pool.dirty = saved["pool_dirty"]
    if automatic:
        frontier.reserve = pool.reserve
        frontier.lanes.update(pool.leagues())
    if saved and not work.limited:
        frontier.recycle(None, all_failed=work.count_sightings)
        if retry_exhausted:
            frontier.recycle(utc_now())
            saved.get("progress", {}).update(dry=0, last_reseed=0)
            discovery_state = saved.get("discovery")
            if discovery_state is not None and not discovery_state.get("pending"):
                discovery_state.update(requests=0, leaderboards=[], probes=[])
    progress = CrawlProgress(selection, pool, frontier, target, automatic, saved.get("progress", {}),
                             expand=not fixed)
    client = discovery = snapshot = None
    committed_counts = Counter(saved.get("counts"))
    committed_outcomes = Counter(saved.get("player_outcomes"))
    player_outcomes = committed_outcomes.copy()
    api_errors = {}
    catalogue = saved.get("catalogue", {"status": "not_checked", "snapshot_id": None})
    elapsed = saved.get("elapsed_s", 0)
    status = "target_reached"

    unsaved, saved_at = 0, None

    def checkpoint(counts=None, outcome=None, *, batch=False, flush_pending=False, timed=False):
        """Commit the crawl so far; with ``batch``, only once enough logs or time have passed."""
        nonlocal unsaved, saved_at
        committed_counts.update(counts or {})
        if outcome:
            committed_outcomes[outcome] += 1
        if flush_pending and not unsaved:
            return
        if timed and time.monotonic() - saved_at < COMMIT_INTERVAL_S:
            return
        unsaved += not flush_pending
        if (batch and saved_at is not None and unsaved < COMMIT_LOGS
                and time.monotonic() - saved_at < COMMIT_INTERVAL_S):
            return
        work.state.update(lanes=sorted(lane for lane in frontier.lanes if lane is not None),
                          pops=frontier.pops, lane_pops=frontier.turn)
        work.state["checkpoint"] = {
            "starting_tags": starting_tags, "pool_now": pool.now, "pool_entries": pool.entries,
            "pool_sources": pool.sources, "pool_warnings": pool.warnings, "pool_dirty": pool.dirty,
            "pool_hints": {tag: sorted(arenas) for tag, arenas in pool.hints.items()},
            "elapsed_s": elapsed + time.monotonic() - started, "counts": committed_counts,
            "player_outcomes": committed_outcomes, "catalogue": catalogue,
            "progress": progress.state(), "discovery": discovery.state() if discovery else {},
        }
        if client:
            progress.fetch_problems.extend(client.take_fetch_problems())
        progress.flush(discovery.pending if discovery else None)
        pool.changed.clear()
        unsaved, saved_at = 0, time.monotonic()

    if work.limited:
        status = "size_limit"
    elif deadline is not None and time.monotonic() >= deadline:
        status = "timeout"
    elif None in tags:
        player_outcomes["bad_tag"] += 1
        status = "api_failure"
    elif target > work.count:
        try:
            key = get_api_key()
            if not key:
                raise RuntimeError("no API key")
        except RuntimeError:
            api_errors["missing_credentials"] = 1
            status = "api_failure"
        else:
            headers = {"Authorization": f"Bearer {key}"}
            client = BattleLogClient(deadline, headers, max_workers,
                                     pause_on_failure=progress.unlimited)
            if catalogue["status"] == "not_checked":
                remaining = client.remaining()
                catalogue_timeout = 5 if remaining is None else min(5, remaining / 2)
                snapshot, catalogue = refresh_catalogue(headers, timeout=catalogue_timeout)
            elif catalogue["snapshot_id"]:
                snapshot = load_snapshot(catalogue["snapshot_id"])
            if catalogue["status"] != "fresh":
                print(f"Warning: catalogue {catalogue['status']} ({catalogue['error']})",
                      file=sys.stderr)
            discovery = SeedDiscovery(pool, frontier, client, checkpoint, saved.get("discovery", {}))
            checkpoint()
            progress.crawl(client, discovery, starting_tags, max_workers, print_every, diagnostic,
                           checkpoint)
            pool.save()

            player_outcomes.update(client.player_outcomes)
            api_errors = dict(client.errors)
            healthy = {"fetched", "empty_log"} | ({"bad_tag"} if automatic or fixed else set())
            if work.limited:
                status = "size_limit"
            elif client.authentication_failed.is_set() or client.unavailable.is_set():
                status = "api_failure"
            elif work.count == target or (diagnostic and any(
                probe["eligible"] for probe in discovery.probes
            )):
                status = "target_reached"
            elif client.remaining() == 0:
                status = "timeout"
            elif client.player_outcomes.keys() - healthy:
                status = "api_failure"
            else:
                status = "exhausted"
    if snapshot is None and catalogue["snapshot_id"]:
        snapshot = load_snapshot(catalogue["snapshot_id"])

    for key, count in saved.get("counts", {}).items():
        if key.startswith("error:"):
            name = key.removeprefix("error:")
            api_errors[name] = api_errors.get(name, 0) + count
    fetched = player_outcomes["fetched"] + player_outcomes["empty_log"]
    rejected = progress.rejected + progress.selection_rejections
    selected = progress.coverage.report()
    discovery_state = discovery.state() if discovery else saved.get("discovery", {})
    probes = discovery_state.get("probes", [])
    leaderboards = discovery_state.get("leaderboards", [])
    discovery_requests = discovery_state.get("requests", 0)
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
        "elapsed_s": round(elapsed + time.monotonic() - started, 3),
        "players_discovered": frontier.count(),
        "players_fetched": fetched,
        "players_failed": sum(player_outcomes.values()) - fetched,
        "players_queued": len(frontier),
        "players_pending": max(0, frontier.count() - len(frontier) - sum(player_outcomes.values())),
        "player_outcomes": dict(player_outcomes),
        "requests": saved.get("counts", {}).get("requests", 0) + (client.requests if client else 0),
        "retries": saved.get("counts", {}).get("retries", 0) + (client.retries if client else 0),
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
    naming = ap.add_mutually_exclusive_group()
    naming.add_argument("--name", help="name for this crawl (default: generated)")
    naming.add_argument("--resume", metavar="NAME", help="continue this crawl with its saved settings")
    ap.add_argument("--target", type=_nonnegative_int,
                    help="new decks to save (default: 50000, or unlimited with --max-store-gb)")
    ap.add_argument("--max-store-gb", type=_positive_gb,
                    help="pause after the shared store passes this size in decimal GB")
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
    ap = argparse.ArgumentParser(allow_abbrev=False, description="BFS crawl the Clash Royale API for opponent decks")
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


FILTER_ARGUMENTS = {
    "mode": "modes", "arena": "arenas", "trophies": "trophy_ranges", "league": "ranked_leagues",
    "battle_from": "battle_from", "battle_to": "battle_to", "max_battle_age": "max_battle_age_days",
}


def _resume_options(args, config):
    if args.target is not None and args.target != config["target"]:
        raise ValueError("--target differs from the saved crawl")
    if args.leaderboard is not None and args.leaderboard != (config["leaderboard"] or {}).get("scope"):
        raise ValueError("--leaderboard differs from the saved crawl")
    if args.seed is not None and list(map(seeds.player_tag, args.seed)) != list(
        map(seeds.player_tag, config["seed"] or ())
    ):
        raise ValueError("--seed differs from the saved crawl")
    saved = config["selection"]
    for argument, key in FILTER_ARGUMENTS.items():
        supplied = getattr(args, argument)
        if supplied is None:
            continue
        if isinstance(supplied, list):
            supplied = list(dict.fromkeys(supplied))
            if argument == "trophies":
                supplied = list(map(list, supplied))
        if supplied != saved[key]:
            raise ValueError(f"--{argument.replace('_', '-')} differs from the saved crawl")
    return population.Population.from_settings(saved)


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


def _crawl_named(work, config, selection, *, retry_exhausted=False):
    target = math.inf if config["target"] is None else config["target"]
    leaderboard = config["leaderboard"]
    while True:
        work.check_size()
        if work.limited:
            return {"status": "size_limit", "accepted": work.saved, "new_decks": work.saved,
                    "sightings": work.sightings, "known_decks": work.sightings - work.saved}
        if leaderboard is not None and "tags" not in leaderboard:
            try:
                headers = {"Authorization": f"Bearer {get_api_key()}"}
                tags = leaderboard_players(leaderboard["scope"], headers)
                if not tags:
                    raise ValueError("the leaderboards listed no players")
            except (RuntimeError, ValueError, requests.RequestException) as error:
                if not math.isinf(target):
                    return {"status": "api_failure", "error": str(error)}
                print(f"Leaderboard unavailable; retrying in {RETRY_WAIT_S}s", file=sys.stderr)
                time.sleep(RETRY_WAIT_S)
                continue
            leaderboard.update(tags=tags, fetched_at=utc_now())
            work.db.execute("UPDATE crawls SET settings = ? WHERE crawl_id = ?",
                            (json.dumps(config), work.id))
        stats, _ = _crawl(work, config["seed"], target, config["workers"], config["max_time"],
                          500, selection, leaderboard=(leaderboard or {}).get("tags"),
                          retry_exhausted=retry_exhausted)
        if not math.isinf(target) or stats["status"] == "size_limit":
            return stats
        # A fresh client clears its authentication and transport state. Sleep
        # before retrying an outage. When the frontier runs out, try the oldest
        # logs next, then wait if none are due.
        if stats["status"] == "api_failure":
            print(f"API unavailable; retrying in {RETRY_WAIT_S}s", file=sys.stderr, flush=True)
            time.sleep(RETRY_WAIT_S)
        frontier = Frontier(work, ())
        if not frontier:
            before = (datetime.now(timezone.utc) - REFETCH_AFTER).isoformat(timespec="milliseconds")
            frontier.recycle(before.replace("+00:00", "Z"))
            if not frontier:
                saved = work.state.get("checkpoint", {})
                # An unavailable bootstrap leaderboard must not leave an
                # automatic crawl with no source of players on later passes.
                discovery = saved.get("discovery")
                if discovery is not None and not discovery["pending"]:
                    discovery.update(requests=0, leaderboards=[], probes=[])
                if stats["status"] != "api_failure":
                    print(f"No players due for another fetch; waiting {RETRY_WAIT_S}s",
                          file=sys.stderr, flush=True)
                    time.sleep(RETRY_WAIT_S)


def run(args, *, store_path=None):
    store_path = STORE_PATH if store_path is None else store_path
    resume = args.resume is not None
    name = args.resume if resume else args.name
    if name is None:
        name = f"crawl-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
    stats = {"status": "output_error", "crawl": name}
    try:
        if not name.strip():
            raise ValueError("crawl name must not be blank")
        selection = None if resume else _selection(args)
        if not resume and selection is None:
            return EXIT_CODES["invalid_filters"]
        with crawl_lock(store_path, name), BattleStore(store_path) as store:
            db = store._db
            row = db.execute(
                "SELECT crawl_id, settings, finished_at FROM crawls WHERE name = ?", (name,)
            ).fetchone()
            if resume:
                if row is None:
                    raise ValueError(f"unknown crawl: {name}")
                crawl_id, settings, finished_at = row
                config = json.loads(settings)
                if "fresh_test" in config:
                    raise ValueError("resume this crawl with exp.py fresh-test --resume")
                if config.get("source_schema") != SOURCE_SCHEMA or "selection" not in config:
                    raise ValueError("crawl has no compatible saved collection settings")
                if finished_at is not None:
                    CrawlState(store, crawl_id).clear_queue()
                    raise ValueError("crawl is already finished")
                selection = _resume_options(args, config)
                for option in ("workers", "max_time", "max_store_gb"):
                    supplied = getattr(args, option)
                    if supplied is not None:
                        config[option] = supplied
            else:
                if row is not None:
                    raise ValueError("crawl name exists; use --resume for an unfinished crawl")
                config = _start_options(args, selection)
            if config["target"] is None and config["max_time"] is not None:
                raise ValueError("--max-time requires --target when using --max-store-gb")
            if resume:
                db.execute("UPDATE crawls SET settings = ?, status = 'running' WHERE crawl_id = ?",
                           (json.dumps(config), crawl_id))
            else:
                crawl_id = store.create_crawl(name, settings=config, filters=selection.settings,
                                              started_at=utc_now())
            print(f"Crawl {name}", file=sys.stderr, flush=True)
            size = config["max_store_gb"]
            work = CrawlState(store, crawl_id, int(size * 10**9) if size is not None else None)
            try:
                try:
                    stats = _crawl_named(work, config, selection)
                except KeyboardInterrupt:
                    saved, sightings = db.execute(
                        "SELECT new_decks, sightings FROM crawls WHERE crawl_id = ?", (work.id,)
                    ).fetchone()
                    stats = {"status": "interrupted", "accepted": saved, "new_decks": saved,
                             "sightings": sightings, "known_decks": sightings - saved}
                stats.update(crawl=name, store_bytes=store.size_bytes)
                finished = stats["status"] in {"target_reached", "exhausted"}
                work.finish(stats["status"], stats, utc_now() if finished else None)
            finally:
                # A reader or another writer can still need the WAL. Keep its
                # normal busy timeout for writes, and checkpoint without waiting.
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
