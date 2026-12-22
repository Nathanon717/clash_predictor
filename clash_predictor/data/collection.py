"""Breadth-first battle-log crawl against the Clash Royale API."""

import argparse
import hashlib
import sqlite3
import json
import math
import re
import sys
import time
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from queue import Empty, Queue
from statistics import median
from threading import Condition, Event, Lock, Thread, local
from uuid import uuid4

import requests

from clash_predictor.config import API_BASE, EXCLUDED_TAGS, get_api_key
from clash_predictor.data import population, seeds
from clash_predictor.data.catalogue import load_snapshot, refresh_catalogue, utc_now
from clash_predictor.data.collection_state import Work, output_lock
from clash_predictor.data.dataset import (
    check_deck_header, check_deck_rows, iter_entries, dataset_path, save_dataset,
)
from clash_predictor.data.observations import (
    SOURCE_SCHEMA, build_observation, canonical_source_line, legacy_deck, project_observations,
)
from clash_predictor.data.preparation import (
    TrainingStage, catalogue_mapping, merge_mappings, projection_metadata,
)
from clash_predictor.vocab import PINNED_MAPPING, vocab_hash, vocabulary_from_metadata

# Training projections a collection can publish or extend: the current catalogue
# with numeric evolution levels, or the pinned legacy vocabulary without a catalogue.
PROJECTIONS = {("levels", "catalogue"), ("legacy", "observed")}

BATTLE_TIME = re.compile(r"[0-9]{8}T[0-9]{6}\.[0-9]{3}Z")
EXIT_CODES = {"target_reached": 0, "exhausted": 1, "api_failure": 2, "timeout": 3,
              "output_error": 4, "invalid_filters": 2, "interrupted": 130}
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
    def __init__(self, deadline, headers, max_workers=STARTING_CONCURRENCY):
        self.deadline = deadline
        self.headers = headers
        self.stopped = Event()
        self.authentication_failed = Event()
        self.lock = Lock()
        self.slot_free = Condition(self.lock)
        self.concurrency = Concurrency(max_workers)
        self.active = 0
        self.throttled_until = 0
        self.requests = self.retries = 0
        self.errors = Counter()
        self.player_outcomes = Counter()
        self.measured = local()

    def measure(self, request):
        counts = self.measured.counts = Counter()
        return (*request(), counts)

    def remaining(self):
        return None if self.deadline is None else max(0, self.deadline - time.monotonic())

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
                if self.stopped.is_set() or self.authentication_failed.is_set() or remaining == 0:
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
            if not retryable:
                break
        return outcome, None

    def record_player(self, outcome):
        with self.lock:
            if outcome != "cancelled" and not self.stopped.is_set() and self.remaining() != 0:
                self.player_outcomes[outcome] += 1
                if outcome == "authentication_failed":
                    self.authentication_failed.set()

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
                client.record_player(outcome)
                results.put((tag, outcome, battles, counts))


def _battle_logs(frontier, client, max_workers, refill):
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

    def halted():
        return client.remaining() == 0 or client.authentication_failed.is_set()

    try:
        for tag in frontier.pending():
            dispatch(tag)
        while not halted():
            while in_flight < client.window():
                # Logs still in flight may refill an empty frontier without a reseed.
                if in_flight and not frontier:
                    break
                if not refill() or halted():
                    return
                tag = frontier.pop()
                if tag is None:
                    break
                dispatch(tag)
            if not in_flight:
                return
            remaining = client.remaining()
            try:
                result = results.get(timeout=0.25 if remaining is None else min(0.25, remaining))
            except Empty:
                continue
            if halted():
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
    if not isinstance(value, str) or not BATTLE_TIME.fullmatch(value):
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
        self.reserve = None
        self.focus = frozenset()
        self.lanes = {None, *(work.get("lanes") or ())}
        # An excluded player is never queued or probed, including one an older run queued.
        for tag in EXCLUDED_TAGS:
            self.db.execute("INSERT INTO players (tag, state) VALUES (?, 'excluded') "
                            "ON CONFLICT (tag) DO UPDATE SET state = 'excluded'", (tag,))
        for tag in tags:
            self.discover(tag, relevant=True)

    def discover(self, tag, relevant, league=None):
        state = "relevant" if relevant else "other"
        self.db.execute("INSERT OR IGNORE INTO players (tag, state, league) VALUES (?, ?, ?)",
                        (tag, state, league))
        if league is not None:
            self.db.execute("UPDATE players SET league = ? WHERE tag = ?", (league, tag))
            self.add_lanes((league,))
        if relevant:
            self.move(tag, "relevant", previous="other")

    def add_lanes(self, leagues):
        new = set(leagues) - self.lanes
        if new:
            self.lanes |= new
            self.work.put("lanes", sorted(lane for lane in self.lanes if lane is not None))

    def _position(self):
        return self.db.execute("SELECT coalesce(max(seq), 0) + 1 FROM players").fetchone()[0]

    def move(self, tag, state, *, previous=None):
        # Advancing the row ID moves a promoted or dispatched player to the tail.
        self.db.execute(
            "UPDATE players SET seq = ?, state = ? "
            "WHERE tag = ? AND (? IS NULL OR state = ?)",
            (self._position(), state, tag, previous, previous),
        )

    def claim(self, tag, state="probe"):
        self.discover(tag, relevant=True)
        self.move(tag, state)

    def attempted(self, tag):
        row = self.db.execute("SELECT state FROM players WHERE tag = ?", (tag,)).fetchone()
        return row is not None and row[0] in {"pending", "probe", "done", "excluded"}

    def complete(self, tag):
        self.db.execute("UPDATE players SET state = 'done' WHERE tag = ?", (tag,))

    def pending(self):
        return [tag for tag, in self.db.execute(
            "SELECT tag FROM players WHERE state = 'pending' ORDER BY seq"
        )]

    def count(self, *states):
        if not states:
            return self.db.execute(
                "SELECT count(*) FROM players WHERE state != 'excluded'"
            ).fetchone()[0]
        placeholders = ",".join("?" for _ in states)
        return self.db.execute(
            f"SELECT count(*) FROM players WHERE state IN ({placeholders})", states
        ).fetchone()[0]

    def _lane_head(self, lane, states):
        for state in states:
            row = self.db.execute(
                "SELECT tag FROM players WHERE state = ? AND league IS ? ORDER BY seq LIMIT 1",
                (state, lane),
            ).fetchone()
            if row:
                return row[0]
        return None

    def pop(self):
        pops = (self.work.get("pops") or 0) + 1
        preferred = "other" if pops % 4 == 0 else "relevant"
        states = (preferred, "other" if preferred == "relevant" else "relevant")
        lanes = sorted(self.lanes | self.focus, key=lambda lane: (lane is not None, lane or 0))
        groups = [lanes]
        if self.focus:
            groups = [[lane for lane in lanes if lane in self.focus],
                      [lane for lane in lanes if lane not in self.focus]]
        turn = self.work.get("lane_pops") or 0
        for group in groups:
            for offset in range(len(group)):
                lane = group[(turn + offset) % len(group)]
                tag = self._lane_head(lane, states)
                if tag is None and lane is not None and self.reserve is not None:
                    for candidate in self.reserve(lane):
                        self.discover(candidate, relevant=True, league=lane)
                    tag = self._lane_head(lane, states)
                if tag:
                    self.work.put("pops", pops)
                    self.work.put("lane_pops", turn + offset + 1)
                    self.move(tag, "pending")
                    return tag

    def __bool__(self):
        return self.db.execute(
            "SELECT 1 FROM players WHERE state IN ('relevant', 'other') LIMIT 1"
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
        return self.pool.choose(attempted, explore=explore)

    def _leaderboard(self, path):
        if self.pending is None:
            self.pending = {"path": path}
            self.requests += 1
            self.checkpoint()
        outcome, items, counts = _probe_request(
            self.client, lambda session: self.client.leaderboard(path, session)
        )
        if outcome in {"cancelled", "authentication_failed"} or self.client.remaining() == 0:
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
        if self.client.remaining() == 0 or self.client.authentication_failed.is_set():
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
            self.frontier.claim(tag)
            self.pending = {"tag": tag, "source": source, "stage": stage}
            self.requests += 1
            self.checkpoint()
        tag = self.pending["tag"]
        outcome, battles, counts = _probe_request(
            self.client, lambda session: self.client.fetch(tag, session, attempts=1)
        )
        self.client.record_player(outcome)
        if (outcome == "cancelled" or self.client.remaining() == 0
                or outcome == "authentication_failed" and not diagnostic):
            return None
        return {**self.pending, "outcome": outcome}, battles, counts

    def finish(self, probe, counts):
        self.probes.append(probe)
        self.pending = None
        self.frontier.complete(probe["tag"])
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
        self.duplicates = saved.get("duplicates", 0)
        self.dry = saved.get("dry", 0)
        self.last_reseed = saved.get("last_reseed", 0)
        self.start_yield = saved.get("start_yield", {})
        self.startup_done = saved.get("startup_done", False)

    def state(self):
        return {"rejected": self.rejected, "selection_rejections": self.selection_rejections,
                "coverage": self.coverage.report(), "duplicates": self.duplicates, "dry": self.dry,
                "last_reseed": self.last_reseed, "start_yield": self.start_yield,
                "startup_done": self.startup_done}

    def consume(self, owner, outcome, battles, *, diagnostic=False):
        coverage = population.PopulationCoverage()
        collected_at = utc_now()
        accepted, eligible, sample = 0, 0, 0
        latest_activity = ""
        eligible_ids = set()
        rejection_counts = Counter()
        log = _log_span(battles)
        for battle in battles or ():
            try:
                identity = _identity(battle)
            except ValueError:
                if self.work.accepted < self.target:
                    self.rejected["malformed_battle"] += 1
                continue
            if identity is None:
                if self.work.accepted < self.target:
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
            full = self.work.accepted >= self.target
            if not full and not diagnostic and self.expand:
                self.frontier.discover(tag, relevant=not self.automatic,
                                       league=own_fields.battle_league)
            duplicate = self.work.has_id(observation_id)
            if duplicate and not full:
                self.duplicates += 1
            try:
                observation = build_observation(
                    battle, observation_id, tag, opposing_tag, battle_time, collected_at, log
                )
            except ValueError as error:
                if not full and not duplicate:
                    self.rejected[str(error)] += 1
                continue
            fields = population.BattleFields(observation)
            reason = self.selection.rejection(fields)
            self.pool.discover(tag, fields, battle_time)
            if reason:
                rejection_counts[reason] += 1
                if not full and not duplicate:
                    self.selection_rejections[reason] += 1
                continue
            if observation_id not in eligible_ids:
                eligible_ids.add(observation_id)
                eligible += 1
            if full or diagnostic:
                continue
            if self.expand:
                self.frontier.discover(tag, relevant=True, league=fields.battle_league)
            if not duplicate:
                self.work.append(observation)
                self.coverage.record(fields)
                accepted += 1

        if not diagnostic:
            accepted += self._keep_owner_decks(battles, collected_at, log)
        report = coverage.report()
        self.pool.record(owner, outcome, report, sample, eligible, latest_activity)
        return {"sample": sample, "eligible": eligible, "accepted": accepted,
                "selection_rejections": dict(rejection_counts), "owner_coverage": report}

    def _keep_owner_decks(self, battles, collected_at, log):
        """Save the log owner's deck from each battle not already seen in the opponent's log.

        An ID names one player in one battle, so either player's log yields the same one.
        Rejection counts stay per battle and come from the opponent's side.
        """
        accepted = 0
        for battle in battles or ():
            if self.work.accepted >= self.target:
                break
            try:
                identity = _identity(battle)
                if identity is None or not identity[1] or battle["team"][0].get("cards") is None:
                    continue
                opposing_tag, tag, _, battle_time = identity
                observation_id = f"{tag}_{battle['battleTime']}"
                if self.work.has_id(observation_id):
                    self.duplicates += 1
                    continue
                observation = build_observation(battle, observation_id, tag, opposing_tag,
                                                battle_time, collected_at, log, side="owner")
            except ValueError:
                continue
            fields = population.BattleFields(observation)
            if self.selection.rejection(fields):
                continue
            self.work.append(observation)
            self.coverage.record(fields)
            accepted += 1
        return accepted

    def crawl(self, client, discovery, starting_tags, max_workers, print_every, diagnostic,
              checkpoint):
        started = time.monotonic()
        if (self.automatic or diagnostic) and not self.startup_done:
            while self.work.accepted < self.target and (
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
            if client.remaining() == 0 or client.authentication_failed.is_set():
                return
            self.startup_done = True
            checkpoint()
        if (diagnostic or self.work.accepted >= self.target
                or self.automatic and self.dry >= DRY_LIMIT):
            client.stop()
            return

        # Between logs every change is consistent, so an interrupt can keep it.
        between_logs = True

        def replenish():
            nonlocal between_logs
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
                        if probe["accepted"]:
                            self.dry = self.last_reseed = 0
                        discovery.finish(probe, counts)
                        if self.frontier or self.work.accepted >= self.target:
                            break
                    between_logs = True
            return self.work.accepted < self.target

        manual_starts = set() if self.automatic else set(starting_tags)
        initial = self.work.accepted
        printed_at = started
        next_progress = (initial // print_every + 1) * print_every if print_every else 0
        try:
            with closing(_battle_logs(self.frontier, client, max_workers, replenish)) as logs:
                for tag, outcome, battles, counts in logs:
                    between_logs = False
                    result = self.consume(tag, outcome, battles)
                    if tag in manual_starts:
                        self.start_yield[tag] = {"outcome": outcome, **result}
                    if result["accepted"]:
                        self.dry = self.last_reseed = 0
                    else:
                        self.dry += 1
                    self.frontier.complete(tag)
                    checkpoint(counts, outcome, batch=True)
                    between_logs = True
                    if (print_every and self.work.accepted >= next_progress
                            and time.monotonic() - printed_at >= PROGRESS_INTERVAL_S):
                        printed_at = time.monotonic()
                        elapsed = max(time.monotonic() - started, 0.001)
                        print(f"{self.work.accepted:,}/{self.target:,} collected, "
                              f"{self.target - self.work.accepted:,} remaining, "
                              f"{(self.work.accepted - initial) / elapsed:,.1f}/s, "
                              f"{len(self.frontier):,} queued, "
                              f"{client.concurrency.limit} parallel", file=sys.stderr, flush=True)
                        next_progress = (self.work.accepted // print_every + 1) * print_every
                    if self.work.accepted >= self.target or self.automatic and self.dry >= DRY_LIMIT:
                        break
        except KeyboardInterrupt:
            if between_logs:
                checkpoint()
            raise
        checkpoint()


def crawl(seed, target, existing_ids=None, arena=None, max_workers=8,
          max_time=None, print_every=500, *, selection=None, diagnostic=False):
    selection = selection if selection is not None else population.Population(
        arenas=(arena,) if arena else (),
    )
    with closing(sqlite3.connect(":memory:")) as db:
        work = Work(db)
        for identity in existing_ids or ():
            work.remember_id(identity)
        stats, snapshot = _crawl(work, seed, target, max_workers, max_time, print_every,
                                 selection, diagnostic)
        return list(work.observations()), stats, snapshot


def _crawl(work, seed, target, max_workers, max_time, print_every, selection, diagnostic=False,
           leaderboard=None):
    started = time.monotonic()
    deadline = None if max_time is None else started + max_time
    supplied = [seed] if isinstance(seed, str) else list(seed or ())
    tags = list(dict.fromkeys(seeds.player_tag(tag) for tag in supplied))
    # A leaderboard crawl reads only the listed players' logs and never follows opponents.
    fixed = leaderboard is not None
    automatic = not supplied and not fixed
    saved = work.get("checkpoint") or {}
    starting_tags = saved.get("starting_tags", [tag for tag in tags if tag])
    frontier = Frontier(work, () if saved else (leaderboard if fixed else starting_tags))
    frontier.focus = frozenset(selection.leagues) if selection is not None else frozenset()
    pool = seeds.SeedPool(selection, saved.get("pool_now") or utc_now())
    if saved:
        entries = work.seed_entries()
        pool.entries = {tag: entries[tag] for tag in saved["pool_order"]}
        pool.sources = saved["pool_sources"]
        pool.hints = {tag: set(arenas) for tag, arenas in saved["pool_hints"].items()}
        pool.warnings = saved["pool_warnings"]
        pool.dirty = saved["pool_dirty"]
    else:
        pool.changed.update(pool.entries)
    if automatic:
        frontier.reserve = pool.reserve
        frontier.add_lanes(pool.leagues())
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

    def checkpoint(counts=None, outcome=None, *, batch=False):
        """Commit the crawl so far; with ``batch``, only once enough logs or time have passed."""
        nonlocal unsaved, saved_at
        committed_counts.update(counts or {})
        if outcome:
            committed_outcomes[outcome] += 1
        unsaved += 1
        if (batch and saved_at is not None and unsaved < COMMIT_LOGS
                and time.monotonic() - saved_at < COMMIT_INTERVAL_S):
            return
        work.update_seed_entries(pool.entries, pool.changed)
        work.put("checkpoint", {
            "starting_tags": starting_tags, "pool_now": pool.now, "pool_order": list(pool.entries),
            "pool_sources": pool.sources, "pool_warnings": pool.warnings, "pool_dirty": pool.dirty,
            "pool_hints": {tag: sorted(arenas) for tag, arenas in pool.hints.items()},
            "elapsed_s": elapsed + time.monotonic() - started, "counts": committed_counts,
            "player_outcomes": committed_outcomes, "catalogue": catalogue,
            "progress": progress.state(), "discovery": discovery.state() if discovery else {},
        })
        work.db.commit()
        pool.changed.clear()
        unsaved, saved_at = 0, time.monotonic()

    if deadline is not None and time.monotonic() >= deadline:
        status = "timeout"
    elif None in tags:
        player_outcomes["bad_tag"] += 1
        status = "api_failure"
    elif target > work.accepted:
        try:
            key = get_api_key()
            if not key:
                raise RuntimeError("no API key")
        except RuntimeError:
            api_errors["missing_credentials"] = 1
            status = "api_failure"
        else:
            headers = {"Authorization": f"Bearer {key}"}
            client = BattleLogClient(deadline, headers, max_workers)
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
            if client.authentication_failed.is_set():
                status = "api_failure"
            elif work.accepted == target or (diagnostic and any(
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
        "accepted": work.accepted,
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
        "battles_skipped_dup": progress.duplicates,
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


def add_arguments(ap):
    ap.add_argument("--out", required=True, help="dataset filename (under data/datasets/)")
    ap.add_argument("--target", type=_nonnegative_int,
                    help="additional observations before deduplication (default: 50000)")
    add_seed_arguments(ap)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--extend", action="store_true",
                      help="add observations to --out, skipping IDs already in it")
    mode.add_argument("--resume", action="store_true", help="continue saved work for --out")
    mode.add_argument("--replace", action="store_true", help="allow replacing an existing --out")
    ap.add_argument("--workers", type=_positive_int, help="most parallel log requests; a crawl starts at "
                         f"{STARTING_CONCURRENCY} and adapts (default: {DEFAULT_WORKERS})")
    ap.add_argument("--leaderboard", choices=LEADERBOARD_SCOPES,
                    help="read only Path of Legends leaderboard players' logs, never their opponents': "
                         "the global top 1000, or that plus every country's top 1000")
    ap.add_argument("--dedupe", action="store_true", default=None, help="collapse identical decks before saving")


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
    ap.epilog = "Use %(prog)s diagnose to check credentials and seeds without creating a dataset."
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


def _population_policy(settings):
    return {key: sorted(map(repr, settings[key])) if isinstance(settings[key], list) else settings[key]
            for key in FILTER_ARGUMENTS.values()}


def _resume_options(args, config):
    if config is None or config.get("complete"):
        raise ValueError("no unfinished collection for this output")
    for option in ("target", "dedupe"):
        supplied = getattr(args, option)
        if supplied is not None and supplied != config[option]:
            raise ValueError(f"--{option} differs from the saved run")
    if args.leaderboard is not None and args.leaderboard != (config.get("leaderboard") or {}).get("scope"):
        raise ValueError("--leaderboard differs from the saved run")
    if args.seed is not None and list(map(seeds.player_tag, args.seed)) != list(
        map(seeds.player_tag, config["seed"] or ())
    ):
        raise ValueError("--seed differs from the saved run")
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
            raise ValueError(f"--{argument.replace('_', '-')} differs from the saved run")
    return population.Population.from_settings(saved)


def _file_digest(path):
    if path.exists():
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    return None


def _check_destination(path, config):
    current = _file_digest(path)
    if current == config["baseline_digest"]:
        return current is not None
    if current:
        with closing(iter_entries(path, strict=True)) as entries:
            meta = next(entries, {})
        if meta.get("_meta") and meta.get("collection_run_id") == config["run_id"]:
            return True
    raise ValueError("output changed since the collection started")


def _import_baseline(work, path, selection, previous, digest):
    history, warnings = [], []
    count = 0
    known_filters = False
    baseline = {}
    projection = {"policy": "legacy", "mapping": None, "snapshot_id": None}
    rows_hash = hashlib.sha256()
    entries = iter_entries(path, strict=True) if digest else ()
    for entry in entries:
        if entry.get("_meta"):
            if baseline or count:
                raise ValueError("expected a single leading metadata record")
            baseline = entry
            check_deck_header(entry)
            mapping = entry.get("mapping", {})
            policy = mapping.get("variant_policy", "legacy")
            if (policy, mapping.get("names", "observed")) not in PROJECTIONS:
                raise ValueError("existing dataset uses a different projection policy")
            if policy == "levels":
                vocabulary_from_metadata(entry)
                if not entry.get("catalogue_snapshot_id"):
                    raise ValueError("existing catalogue dataset has no catalogue snapshot")
                projection = {"policy": policy, "mapping": mapping,
                              "snapshot_id": entry["catalogue_snapshot_id"]}
            filters = entry.get("population_filters")
            if filters:
                compatible = _population_policy(filters) == _population_policy(selection.settings)
                if not compatible:
                    raise ValueError("existing dataset uses a different population selection")
                known_filters = True
            if policy == "legacy" and entry.get("vocab_hash", vocab_hash) != vocab_hash:
                raise ValueError("existing dataset uses a different training vocabulary")
            history = entry.get("collection_history") or []
            warnings = entry.get("extension_warnings", [])
            if entry.get("deduplicated"):
                warnings = [*warnings, "previously collapsed builds cannot recover observation frequencies"]
            if not history and entry.get("source_path"):
                history = [{"source_path": entry["source_path"],
                            "population_filters": filters,
                            "catalogue_snapshot_id": entry.get("catalogue_snapshot_id")}]
                warnings = [*warnings, "older dataset metadata lists only the latest source export"]
            continue
        rows_hash.update(canonical_source_line(entry))
        work.add_baseline(entry)
        if isinstance(entry.get("id"), str):
            work.remember_id(entry["id"])
        count += 1
    check_deck_rows(baseline, count, rows_hash.hexdigest())
    if previous and previous.get("unpublished_history") and previous["baseline_digest"] == digest:
        if _population_policy(previous["selection"]) != _population_policy(selection.settings):
            raise ValueError("previous collection uses a different population selection")
        published_ids = {entry.get("collection_run_id") for entry in history}
        history.extend(entry for entry in previous["unpublished_history"]
                       if entry["collection_run_id"] not in published_ids)
    if digest and not known_filters:
        warnings = [*warnings, "legacy training rows have no verified population filters"]
    if digest and not history:
        warnings = [*warnings, "legacy source IDs are limited to IDs present in training rows"]
    for previous in history:
        source = previous.get("source_path")
        if source:
            for row in iter_entries(source, strict=True):
                if not row.get("_meta") and isinstance(row.get("id"), str):
                    work.remember_id(row["id"])
    return count, history, list(dict.fromkeys(warnings)), projection if digest else None


def _start_run(work, path, args, selection, previous):
    digest = _file_digest(path)
    if previous and not previous.get("complete") and not args.replace:
        raise ValueError("unfinished collection exists; use --resume or --replace")
    if digest and not (args.extend or args.replace):
        raise ValueError("output exists; use --extend or --replace")
    leaderboard = None
    if args.leaderboard:
        if args.seed:
            raise ValueError("--leaderboard cannot be combined with --seed")
        try:
            headers = {"Authorization": f"Bearer {get_api_key()}"}
        except RuntimeError as error:
            raise ValueError(str(error)) from None
        leaderboard = {"scope": args.leaderboard, "fetched_at": utc_now(),
                       "tags": leaderboard_players(args.leaderboard, headers)}
        if not leaderboard["tags"]:
            raise ValueError("the leaderboards listed no players")
    with work.db:
        work.reset()
        count, history, warnings, projection = (0, [], [], None)
        if args.extend:
            count, history, warnings, projection = _import_baseline(
                work, path, selection, previous, digest)
        config = {
            "run_id": uuid4().hex, "seed": args.seed, "target": 50000 if args.target is None else args.target,
            "workers": args.workers or DEFAULT_WORKERS, "dedupe": bool(args.dedupe), "selection": selection.settings,
            "baseline_digest": digest, "existing": count, "history": history, "warnings": warnings,
            "collected_at": utc_now(), "source_schema": SOURCE_SCHEMA, "baseline_projection": projection,
            "leaderboard": leaderboard,
        }
        work.put("run", config)
    return config


class ExportProgress:
    """Report a long export phase on stderr; stdout carries only the final JSON report."""

    def __init__(self, label, total, every=100_000):
        self.label, self.total, self.every = label, total, every
        self.count, self.next = 0, every
        self.started = time.monotonic()
        print(f"{label}: 0/{total:,}", file=sys.stderr, flush=True)

    def advance(self, n=1):
        self.count += n
        if self.count >= self.next:
            elapsed = max(time.monotonic() - self.started, 0.001)
            share = f" ({self.count / self.total:.0%})" if self.total else ""
            print(f"{self.label}: {self.count:,}/{self.total:,}{share}, {self.count / elapsed:,.0f}/s",
                  file=sys.stderr, flush=True)
            self.next = (self.count // self.every + 1) * self.every

    def wrap(self, rows, finish=True):
        for row in rows:
            self.advance()
            yield row
        if finish:
            self.done()

    def done(self):
        print(f"{self.label}: {self.count:,} done in {time.monotonic() - self.started:,.0f}s",
              file=sys.stderr, flush=True)


def _projection(snapshot, baseline):
    """Choose the training projection: the current catalogue, grown over any catalogue baseline."""
    policy = baseline["policy"] if baseline else ("levels" if snapshot else "legacy")
    if policy == "legacy":
        return snapshot, PINNED_MAPPING, "legacy", "observed"
    if snapshot is None:
        snapshot = load_snapshot(baseline["snapshot_id"])
    mapping = catalogue_mapping(snapshot, "levels")
    if baseline:
        mapping = merge_mappings(baseline["mapping"], mapping)
    return snapshot, mapping, "levels", "catalogue"


def _stage_projection(work, snapshot, deduplicate, mapping, variant_policy, names):
    stage = TrainingStage(work.db, deduplicate)
    digest = hashlib.sha256()
    excluded, coverage = Counter(), Counter()
    projected = 0
    progress = ExportProgress("Projecting training rows", work.baseline_count() + work.accepted)
    stage.add(progress.wrap(work.baseline(), finish=False))
    for batch in work.observation_batches():
        progress.advance(len(batch))
        for observation in batch:
            digest.update(canonical_source_line(observation))
        rows, omitted, counts = project_observations(
            batch, snapshot, mapping, variant_policy=variant_policy, names=names)
        projected += len(rows)
        excluded.update(omitted)
        coverage.update(counts)
        stage.add(rows)
    progress.done()
    return stage, digest.hexdigest(), projected, dict(excluded), dict(coverage)


def _history_entry(config, stats):
    return {"collection_run_id": config["run_id"], "source_path": stats.get("source_path"),
            "catalogue_snapshot_id": stats["catalogue"]["snapshot_id"],
            "population_filters": config["selection"], "status": stats["status"],
            "accepted": stats["accepted"], "collected_at": config["collected_at"]}


def _publish(work, path, config, stats, snapshot):
    selection = config["selection"]
    arenas = selection["arenas"]
    manual = stats["seed_discovery"]["requested_tags"]
    run_meta = {
        "collection_run_id": config["run_id"], "seed": manual[0] if len(manual) == 1 else None,
        "starting_tags": stats["seed_discovery"]["starting_tags"],
        "arena": arenas[0] if len(arenas) == 1 else None, "target": config["target"],
        "collected_at": config["collected_at"], "source_schema": SOURCE_SCHEMA,
        "catalogue_snapshot_id": stats["catalogue"]["snapshot_id"],
        "population_filters": selection, "population_coverage": stats["population_coverage"],
    }
    if config.get("leaderboard"):
        board = config["leaderboard"]
        run_meta["leaderboard"] = {"scope": board["scope"], "fetched_at": board["fetched_at"],
                                   "players": len(board["tags"])}
    elapsed = stats["elapsed_s"]
    stats.update(existing=config["existing"], requested=config["target"], saved=0, path=str(path),
                 remaining=config["target"] - work.accepted, extension_warnings=config["warnings"],
                 observations_per_s=round(work.accepted / elapsed, 2) if elapsed else None)
    if work.accepted:
        source = path.parent / "observations" / (
            f"{path.name}.{config['run_id']}.{work.accepted}.json.gz"
        )
        if not source.exists():
            try:
                rows = ExportProgress("Writing raw observations", work.accepted).wrap(work.observations())
                save_dataset(rows, source,
                             meta={**run_meta, "crawl_stats": stats}, replace=False)
            except OSError:
                stats.update(status="output_error", error="could not publish source observations")
                return
        stats["source_path"] = str(source)

    # Runs saved before catalogue projections kept their baseline on the pinned vocabulary.
    legacy = {"policy": "legacy"} if config["existing"] else None
    snapshot, mapping, policy, names = _projection(snapshot, config.get("baseline_projection", legacy))
    stage, digest, projected, excluded, coverage = _stage_projection(
        work, snapshot, config["dedupe"], mapping, policy, names)
    saved = stage.count
    stats.update(projected=projected, projection_exclusions=excluded, catalogue_coverage=coverage,
                 collapsed=config["existing"] + projected - saved)
    status = stats["status"]
    if status == "target_reached" or (projected and status in {"exhausted", "timeout"}):
        stats["saved"] = saved
        meta = {
            **run_meta, **projection_metadata(digest, snapshot, mapping, variant_policy=policy,
                                              names=names, deduplicated=config["dedupe"]),
            **stage.metadata(), "crawl_stats": stats, "source_path": stats.get("source_path"),
            "collection_history": [*config["history"], _history_entry(config, stats)],
            "extension_warnings": config["warnings"],
        }
        try:
            rows = ExportProgress("Writing training dataset", saved).wrap(stage.rows())
            save_dataset(rows, path, meta=meta, replace=_check_destination(path, config))
        except OSError:
            stats.update(status="output_error", error="could not publish dataset", saved=0)


def run(args):
    selection = None if args.resume else _selection(args)
    if not args.resume and selection is None:
        return EXIT_CODES["invalid_filters"]
    path = dataset_path(args.out).resolve()
    directory = path.parent / ".collection"
    stats = {"status": "output_error", "saved": 0, "path": str(path)}
    try:
        with output_lock(directory, path.name), closing(
            sqlite3.connect(directory / f"{path.name}.sqlite3")
        ) as db:
            work = Work(db)
            previous = work.get("run")
            if args.resume:
                config = previous
                selection = _resume_options(args, config)
                if (config["source_schema"] != SOURCE_SCHEMA
                        or config.get("vocab_hash", vocab_hash) != vocab_hash):
                    raise ValueError("saved run uses a different source schema or training vocabulary")
                _check_destination(path, config)
                if args.workers and args.workers != config["workers"]:
                    config["workers"] = args.workers
                    with db:
                        work.put("run", config)
            else:
                config = _start_run(work, path, args, selection, previous)
            try:
                stats = _finish_run(work, path, config, selection, args.max_time)
            except KeyboardInterrupt:
                db.rollback()
                accepted, = db.execute("SELECT count(*) FROM observations").fetchone()
                stats = {"status": "interrupted", "saved": 0, "path": str(path),
                         "accepted": accepted, "remaining": config["target"] - accepted}
    except KeyboardInterrupt:
        stats = {"status": "interrupted", "saved": 0, "path": str(path)}
    except (OSError, EOFError, ValueError, sqlite3.Error) as error:
        stats = {"status": "output_error", "error": str(error), "saved": 0, "path": str(path)}
    print(json.dumps(population.printable(stats), indent=2))
    return EXIT_CODES[stats["status"]]


def _finish_run(work, path, config, selection, max_time):
    db = work.db
    finished = work.get("finished_crawl")
    if finished is None:
        stats, snapshot = _crawl(work, config["seed"], config["target"], config["workers"],
                                 max_time, 500, selection,
                                 leaderboard=(config.get("leaderboard") or {}).get("tags"))
        if stats["status"] in {"target_reached", "exhausted"}:
            with db:
                work.put("finished_crawl", stats)
    else:
        stats = finished
        snapshot_id = stats["catalogue"]["snapshot_id"]
        snapshot = load_snapshot(snapshot_id) if snapshot_id else None
    _publish(work, path, config, stats, snapshot)
    if stats["status"] in {"target_reached", "exhausted"}:
        if stats["status"] == "exhausted" and not stats["projected"]:
            # An exhausted run can have raw rows without a new training gzip.
            config["unpublished_history"] = [
                entry for entry in config["history"] if entry.get("raw_only")
            ]
            if stats.get("source_path"):
                config["unpublished_history"].append({**_history_entry(config, stats),
                                                       "raw_only": True})
        with db:
            work.put("run", {**config, "complete": True})
    return stats


if __name__ == "__main__":
    sys.exit(main())
