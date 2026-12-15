"""Breadth-first battle-log crawl against the Clash Royale API."""

import argparse
import json
import math
import re
import sys
import time
from collections import Counter, OrderedDict
from contextlib import closing
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from queue import Empty, Queue
from threading import Event, Lock, Thread
from uuid import uuid4

import requests

from clash_predictor.config import API_BASE, get_api_key
from clash_predictor.data import population, seeds
from clash_predictor.data.catalogue import refresh_catalogue, utc_now
from clash_predictor.data.dataset import (
    dataset_path, dedupe, load_dataset, save_dataset,
)
from clash_predictor.data.observations import (
    SOURCE_SCHEMA, build_observation, legacy_deck, project_observations,
)
from clash_predictor.data.preparation import projection_metadata

BATTLE_TIME = re.compile(r"[0-9]{8}T[0-9]{6}\.[0-9]{3}Z")
EXIT_CODES = {"target_reached": 0, "exhausted": 1, "api_failure": 2, "timeout": 3,
              "output_error": 4, "invalid_filters": 2}
STARTUP_REQUESTS = 12
DISCOVERY_REQUESTS = 24
STARTING_PLAYERS = 3
RESEED_INTERVAL = 8
DRY_LIMIT = 80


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


class BattleLogClient:
    def __init__(self, deadline, headers):
        self.deadline = deadline
        self.headers = headers
        self.stopped = Event()
        self.authentication_failed = Event()
        self.lock = Lock()
        self.throttled_until = 0
        self.requests = self.retries = 0
        self.errors = Counter()
        self.player_outcomes = Counter()

    def remaining(self):
        return None if self.deadline is None else max(0, self.deadline - time.monotonic())

    def _begin_request(self, ready_at, retry):
        while True:
            with self.lock:
                remaining = self.remaining()
                if self.stopped.is_set() or self.authentication_failed.is_set() or remaining == 0:
                    return None
                delay = max(ready_at, self.throttled_until) - time.monotonic()
                if delay <= 0:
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
        for attempt in range(attempts):
            timeout = self._begin_request(ready_at, attempt > 0)
            if timeout is None:
                return "cancelled", None
            delay = 1.5 * (attempt + 1)
            retryable = True
            try:
                response = session.get(f"{API_BASE}{path}", headers=self.headers, timeout=timeout)
            except requests.RequestException:
                outcome = "transport_error"
            else:
                status = response.status_code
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


def _fetch_logs(client, jobs, results):
    # A worker owns its session. The caller can return at the deadline even if
    # a request is stuck in a network operation that requests cannot cancel.
    with requests.Session() as session:
        while not client.stopped.is_set():
            tag = jobs.get()
            if tag is None:
                break
            outcome, battles = client.fetch(tag, session)
            client.record_player(outcome)
            results.put((tag, outcome, battles))


def _battle_logs(frontier, client, max_workers, refill):
    jobs, results = Queue(), Queue()
    workers = [
        Thread(target=_fetch_logs, args=(client, jobs, results), daemon=True)
        for _ in range(max_workers)
    ]
    for worker in workers:
        worker.start()
    try:
        while client.remaining() != 0 and not client.authentication_failed.is_set():
            if not refill() or client.authentication_failed.is_set() or client.remaining() == 0:
                return
            batch_size = min(max_workers, len(frontier))
            if not batch_size:
                return
            for _ in range(batch_size):
                jobs.put(frontier.pop())
            for _ in range(batch_size):
                remaining = client.remaining()
                if remaining == 0 or client.authentication_failed.is_set():
                    return
                try:
                    result = results.get(timeout=remaining)
                except Empty:
                    return
                if client.remaining() == 0 or client.authentication_failed.is_set():
                    return
                yield result
    finally:
        client.stop()
        for _ in workers:
            jobs.put(None)


def _battle_timestamp(value):
    if not isinstance(value, str) or not BATTLE_TIME.fullmatch(value):
        raise ValueError("invalid battle timestamp")
    timestamp = datetime.strptime(value, "%Y%m%dT%H%M%S.%fZ").replace(tzinfo=timezone.utc)
    return timestamp.isoformat(timespec="milliseconds").replace("+00:00", "Z")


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
    def __init__(self, tags):
        self.discovered = set(tags)
        self.attempted = set()
        self.relevant = OrderedDict.fromkeys(tags)
        self.other = OrderedDict()
        self.pops = 0

    def discover(self, tag, relevant):
        if tag not in self.discovered:
            self.discovered.add(tag)
            (self.relevant if relevant else self.other)[tag] = None
        elif relevant and tag in self.other:
            del self.other[tag]
            self.relevant[tag] = None

    def claim(self, tag):
        self.discovered.add(tag)
        self.attempted.add(tag)
        self.relevant.pop(tag, None)
        self.other.pop(tag, None)

    def pop(self):
        self.pops += 1
        explore = self.other and self.pops % 4 == 0
        queue = self.other if explore or not self.relevant else self.relevant
        tag, _ = queue.popitem(last=False)
        self.claim(tag)
        return tag

    def __len__(self):
        return len(self.relevant) + len(self.other)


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
    Thread(target=lambda: results.put(fetch()), daemon=True).start()
    try:
        return results.get(timeout=remaining)
    except Empty:
        return "cancelled", None


class SeedDiscovery:
    def __init__(self, pool, frontier, client):
        self.pool = pool
        self.frontier = frontier
        self.client = client
        self.paths = iter(seeds.leaderboard_paths(pool.selection))
        self.leaderboards = []
        self.probes = []
        self.requests = 0

    def probe(self, limit, stage, *, manual=False):
        if self.client.remaining() == 0 or self.client.authentication_failed.is_set():
            return None
        if manual:
            if not self.frontier:
                return None
            tag = self.frontier.pop()
            source = "manual"
        else:
            tag = self.pool.choose(self.frontier.attempted, explore=len(self.probes) % 4 == 3)
            # Give leaderboards a chance even when many historical hints remain.
            while self.requests < limit and (tag is None or self.requests == 4):
                path = next(self.paths, None)
                if path is None:
                    break
                self.requests += 1
                outcome, items = _probe_request(
                    self.client, lambda session: self.client.leaderboard(path, session)
                )
                tags = [seeds.player_tag(item.get("tag"))
                        for item in (items or ())[:seeds.LEADERBOARD_LIMIT] if isinstance(item, dict)]
                self.pool.add_leaderboard(tags, path)
                self.leaderboards.append({"path": path, "outcome": outcome,
                                          "candidates": len({tag for tag in tags if tag})})
                if self.client.authentication_failed.is_set() or self.client.remaining() == 0:
                    return None
                tag = self.pool.choose(self.frontier.attempted)
            if tag is None or self.requests >= limit:
                return None
            source = self.pool.sources[tag]
            self.frontier.claim(tag)
        self.requests += 1
        outcome, battles = _probe_request(
            self.client, lambda session: self.client.fetch(tag, session, attempts=1)
        )
        self.client.record_player(outcome)
        probe = {"tag": tag, "source": source, "stage": stage, "outcome": outcome}
        self.probes.append(probe)
        return probe, battles


class CrawlProgress:
    def __init__(self, selection, pool, frontier, target, existing_ids, automatic):
        self.selection = selection
        self.pool = pool
        self.frontier = frontier
        self.target = target
        self.automatic = automatic
        self.seen_ids = set(existing_ids or ())
        self.observations = []
        self.rejected = Counter()
        self.selection_rejections = Counter()
        self.coverage = population.PopulationCoverage()
        self.duplicates = 0
        self.dry = 0
        self.start_yield = {}

    def consume(self, client, owner, outcome, battles, *, diagnostic=False):
        coverage = population.PopulationCoverage()
        collected_at = utc_now()
        accepted, eligible, sample = 0, 0, 0
        latest_activity = ""
        eligible_ids = set()
        rejection_counts = Counter()
        for battle in battles or ():
            if client.remaining() == 0 or client.authentication_failed.is_set():
                break
            try:
                identity = _identity(battle)
            except ValueError:
                if len(self.observations) < self.target:
                    self.rejected["malformed_battle"] += 1
                continue
            if identity is None:
                if len(self.observations) < self.target:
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
            full = len(self.observations) >= self.target
            if not full and not diagnostic:
                self.frontier.discover(tag, relevant=not self.automatic)
            duplicate = observation_id in self.seen_ids
            if duplicate and not full:
                self.duplicates += 1
            try:
                observation = build_observation(
                    battle, observation_id, tag, opposing_tag, battle_time, collected_at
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
            self.frontier.discover(tag, relevant=True)
            if not duplicate:
                self.seen_ids.add(observation_id)
                self.observations.append(observation)
                self.coverage.record(fields)
                accepted += 1

        report = coverage.report()
        if client.remaining() != 0 and not client.authentication_failed.is_set():
            self.pool.record(owner, outcome, report, sample, eligible, latest_activity)
        return {"sample": sample, "eligible": eligible, "accepted": accepted,
                "selection_rejections": dict(rejection_counts), "owner_coverage": report}

    def crawl(self, client, discovery, starting_tags, max_workers, print_every, diagnostic):
        if self.automatic or diagnostic:
            for _ in range(STARTUP_REQUESTS):
                result = discovery.probe(STARTUP_REQUESTS, "startup", manual=not self.automatic)
                if result is None:
                    break
                probe, battles = result
                probe.update(self.consume(client, probe["tag"], probe["outcome"], battles,
                                          diagnostic=diagnostic))
                if self.automatic and probe["eligible"]:
                    starting_tags.append(probe["tag"])
                if len(self.observations) >= self.target or (
                    self.automatic and len(starting_tags) >= STARTING_PLAYERS
                ):
                    break
        if diagnostic or len(self.observations) >= self.target:
            client.stop()
            return

        last_reseed = 0

        def refill():
            nonlocal last_reseed
            if not self.automatic:
                return
            due = self.dry - last_reseed >= RESEED_INTERVAL
            if due or not self.frontier:
                last_reseed = self.dry
                while discovery.requests < DISCOVERY_REQUESTS:
                    result = discovery.probe(DISCOVERY_REQUESTS, "reseed")
                    if result is None:
                        return
                    probe, battles = result
                    probe.update(self.consume(client, probe["tag"], probe["outcome"], battles))
                    if probe["accepted"]:
                        self.dry = last_reseed = 0
                    if self.frontier or len(self.observations) >= self.target:
                        break

        def replenish():
            refill()
            return len(self.observations) < self.target

        manual_starts = set() if self.automatic else set(starting_tags)
        next_progress = print_every
        with closing(_battle_logs(self.frontier, client, max_workers, replenish)) as logs:
            for tag, outcome, battles in logs:
                result = self.consume(client, tag, outcome, battles)
                if tag in manual_starts:
                    self.start_yield[tag] = {"outcome": outcome, **result}
                if len(self.observations) >= self.target:
                    break
                if result["accepted"]:
                    self.dry = last_reseed = 0
                else:
                    self.dry += 1
                if self.automatic and self.dry >= DRY_LIMIT:
                    break
                if print_every and len(self.observations) >= next_progress:
                    print(f"{len(self.observations):,}/{self.target:,} collected, "
                          f"{len(self.frontier):,} queued", file=sys.stderr, flush=True)
                    next_progress = (len(self.observations) // print_every + 1) * print_every


def crawl(seed, target, existing_ids=None, arena=None, max_workers=8,
          max_time=None, print_every=500, *, selection=None, diagnostic=False):
    selection = selection if selection is not None else population.Population(
        arenas=(arena,) if arena else (),
    )
    started = time.monotonic()
    deadline = None if max_time is None else started + max_time
    supplied = [seed] if isinstance(seed, str) else list(seed or ())
    tags = list(dict.fromkeys(seeds.player_tag(tag) for tag in supplied))
    automatic = not supplied
    starting_tags = [tag for tag in tags if tag]
    frontier = Frontier(starting_tags)
    pool = seeds.SeedPool(selection, utc_now())
    progress = CrawlProgress(selection, pool, frontier, target, existing_ids, automatic)
    client = discovery = snapshot = None
    player_outcomes = Counter()
    api_errors = {}
    catalogue = {"status": "not_checked", "snapshot_id": None}
    status = "target_reached"

    if deadline is not None and time.monotonic() >= deadline:
        status = "timeout"
    elif None in tags:
        player_outcomes["bad_tag"] += 1
        status = "api_failure"
    elif target:
        try:
            key = get_api_key()
            if not key:
                raise RuntimeError("no API key")
        except RuntimeError:
            api_errors["missing_credentials"] = 1
            status = "api_failure"
        else:
            headers = {"Authorization": f"Bearer {key}"}
            client = BattleLogClient(deadline, headers)
            remaining = client.remaining()
            catalogue_timeout = 5 if remaining is None else min(5, remaining / 2)
            snapshot, catalogue = refresh_catalogue(headers, timeout=catalogue_timeout)
            if catalogue["status"] != "fresh":
                print(f"Warning: catalogue {catalogue['status']} ({catalogue['error']})",
                      file=sys.stderr)
            discovery = SeedDiscovery(pool, frontier, client)
            progress.crawl(client, discovery, starting_tags, max_workers, print_every, diagnostic)
            pool.save()

            player_outcomes = client.player_outcomes
            api_errors = dict(client.errors)
            healthy = {"fetched", "empty_log"} | ({"bad_tag"} if automatic else set())
            if client.authentication_failed.is_set():
                status = "api_failure"
            elif len(progress.observations) == target or (diagnostic and any(
                probe["eligible"] for probe in discovery.probes
            )):
                status = "target_reached"
            elif client.remaining() == 0:
                status = "timeout"
            elif player_outcomes.keys() - healthy:
                status = "api_failure"
            else:
                status = "exhausted"

    fetched = player_outcomes["fetched"] + player_outcomes["empty_log"]
    rejected = progress.rejected + progress.selection_rejections
    selected = progress.coverage.report()
    probes = discovery.probes if discovery else []
    leaderboards = discovery.leaderboards if discovery else []
    credentials = "unverified"
    if "missing_credentials" in api_errors or "authentication_failed" in api_errors:
        credentials = "missing" if "missing_credentials" in api_errors else "rejected"
    elif fetched or catalogue["status"] == "fresh" or any(
        item["outcome"] in {"fetched", "empty_log"} for item in leaderboards
    ):
        credentials = "accepted"
    seed_report = {
        "mode": "automatic" if automatic else "manual",
        "starting_tags": starting_tags if automatic else [
            tag for tag in starting_tags if tag in frontier.attempted
        ],
        "requested_tags": supplied,
        "manual_start_yield": progress.start_yield,
        "probes": probes,
        "leaderboards": leaderboards,
        "discovery_requests": discovery.requests if discovery else 0,
        "discovery_request_limit": DISCOVERY_REQUESTS if automatic else None,
        "known_candidates": len(pool.sources),
        "untried_candidates": len(pool.sources.keys() - frontier.attempted) if automatic else 0,
        "dry_logs": progress.dry,
        "dry_log_limit": DRY_LIMIT if automatic else None,
        "warnings": pool.warnings,
    }
    if status == "exhausted":
        if progress.dry >= DRY_LIMIT and automatic:
            seed_report["exhaustion_reason"] = "dry_log_limit"
        elif automatic and discovery.requests >= DISCOVERY_REQUESTS:
            seed_report["exhaustion_reason"] = "discovery_request_limit"
        else:
            seed_report["exhaustion_reason"] = "no_suitable_logs" if diagnostic else "frontier_empty"
    stats = {
        "status": status,
        "accepted": len(progress.observations),
        "elapsed_s": round(time.monotonic() - started, 3),
        "players_discovered": len(frontier.discovered),
        "players_fetched": fetched,
        "players_failed": sum(player_outcomes.values()) - fetched,
        "players_queued": len(frontier),
        "players_pending": len(frontier.attempted) - sum(player_outcomes.values()) if client else 0,
        "player_outcomes": dict(player_outcomes),
        "requests": client.requests if client else 0,
        "retries": client.retries if client else 0,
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
    return progress.observations, stats, snapshot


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
    ap.add_argument("--target", type=_nonnegative_int, default=50000,
                    help="additional observations to accept before optional deduplication")
    add_seed_arguments(ap)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--extend", action="store_true",
                      help="add observations to --out, skipping IDs already in it")
    mode.add_argument("--replace", action="store_true", help="allow replacing an existing --out")
    ap.add_argument("--workers", type=_positive_int, default=8)
    ap.add_argument("--dedupe", action="store_true", help="collapse identical decks before saving")


def add_seed_arguments(ap):
    ap.add_argument("--seed", action="append",
                    help="manual starting player tag (repeatable, disables automatic seeding)")
    ap.add_argument("--max-time", type=_duration, default=None, help="wall-clock crawl cap (s)")
    population.add_arguments(ap)


def main():
    if sys.argv[1:2] == ["diagnose"]:
        ap = argparse.ArgumentParser(description="Check credentials, catalogue and candidate logs")
        add_seed_arguments(ap)
        return diagnose(ap.parse_args(sys.argv[2:]))
    ap = argparse.ArgumentParser(description="BFS crawl the Clash Royale API for opponent decks")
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
    print(json.dumps(stats, indent=2))
    return code


def run(args):
    selection = _selection(args)
    if selection is None:
        return EXIT_CODES["invalid_filters"]
    path = dataset_path(args.out).absolute()
    existed = path.exists()
    if existed and not (args.extend or args.replace):
        print(json.dumps({"status": "output_error", "error": "output exists; use --extend or --replace",
                          "saved": 0, "path": str(path)}))
        return EXIT_CODES["output_error"]

    try:
        existing = load_dataset(path) if args.extend and existed else []
    except (OSError, EOFError, UnicodeError):
        print(json.dumps({"status": "output_error", "error": "could not read existing dataset",
                          "saved": 0, "path": str(path)}))
        return EXIT_CODES["output_error"]

    observations, stats, snapshot = crawl(
        args.seed, args.target,
        existing_ids={d["id"] for d in existing if isinstance(d.get("id"), str)},
        max_workers=args.workers, max_time=args.max_time, selection=selection,
    )
    arena = selection.arenas[0] if len(selection.arenas) == 1 else None
    manual = stats["seed_discovery"]["requested_tags"]
    run_meta = {"seed": manual[0] if len(manual) == 1 else None,
                "starting_tags": stats["seed_discovery"]["starting_tags"],
                "arena": arena, "target": args.target,
                "collected_at": utc_now(), "source_schema": SOURCE_SCHEMA,
                "catalogue_snapshot_id": stats["catalogue"]["snapshot_id"],
                "population_filters": stats["population_filters"],
                "population_coverage": stats["population_coverage"]}
    stats.update(existing=len(existing), requested=args.target, saved=0, path=str(path))
    if observations:
        source = path.parent / "observations" / f"{path.name}.{uuid4().hex}.json.gz"
        try:
            save_dataset(observations, source, meta={**run_meta, "crawl_stats": stats}, replace=False)
        except OSError:
            stats.update(status="output_error", error="could not publish source observations")
            print(json.dumps(stats, indent=2))
            return EXIT_CODES["output_error"]
        stats["source_path"] = str(source)

    decks, excluded, coverage = project_observations(observations, snapshot)
    all_decks = existing + decks
    if args.dedupe:
        all_decks = dedupe(all_decks)
    stats.update(projected=len(decks), projection_exclusions=excluded, catalogue_coverage=coverage,
                 collapsed=len(existing) + len(decks) - len(all_decks))
    status = stats["status"]
    if status == "target_reached" or (decks and status in {"exhausted", "timeout"}):
        stats["saved"] = len(all_decks)
        meta = {
            **run_meta, **projection_metadata(observations, snapshot, deduplicated=args.dedupe),
            "deck_count": len(all_decks), "crawl_stats": stats,
            "source_path": stats.get("source_path"),
        }
        try:
            save_dataset(all_decks, path, meta=meta, replace=existed)
        except OSError:
            stats.update(status="output_error", error="could not publish dataset", saved=0)
    print(json.dumps(stats, indent=2))
    return EXIT_CODES[stats["status"]]


if __name__ == "__main__":
    sys.exit(main())
