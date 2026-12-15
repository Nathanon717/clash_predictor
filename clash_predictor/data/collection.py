"""Breadth-first battle-log crawl against the Clash Royale API."""

import argparse
import json
import math
import re
import sys
import time
from collections import Counter, deque
from contextlib import closing
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from queue import Empty, Queue
from threading import Event, Lock, Thread
from uuid import uuid4

import requests

from clash_predictor.config import API_BASE, DEFAULT_SEED_TAG, get_api_key
from clash_predictor.data import population
from clash_predictor.data.catalogue import refresh_catalogue, utc_now
from clash_predictor.data.dataset import (
    dataset_path, dedupe, load_dataset, save_dataset,
)
from clash_predictor.data.observations import (
    SOURCE_SCHEMA, build_observation, legacy_deck, project_observations,
)
from clash_predictor.data.preparation import projection_metadata

PLAYER_TAG = re.compile(r"#?[A-Z0-9]+")
BATTLE_TIME = re.compile(r"[0-9]{8}T[0-9]{6}\.[0-9]{3}Z")
EXIT_CODES = {"target_reached": 0, "exhausted": 1, "api_failure": 2, "timeout": 3,
              "output_error": 4, "invalid_filters": 2}


def _player_tag(value):
    if isinstance(value, str) and PLAYER_TAG.fullmatch(value.upper()):
        return "#" + value.upper().lstrip("#")
    return None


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

    def fetch(self, tag, session):
        url = f"{API_BASE}/players/%23{tag[1:]}/battlelog"
        ready_at = 0
        for attempt in range(3):
            timeout = self._begin_request(ready_at, attempt > 0)
            if timeout is None:
                return "cancelled", None
            delay = 1.5 * (attempt + 1)
            retryable = True
            try:
                response = session.get(url, headers=self.headers, timeout=timeout)
            except requests.RequestException:
                outcome = "transport_error"
            else:
                status = response.status_code
                if status == 200:
                    try:
                        battles = response.json()
                    except (ValueError, RecursionError):
                        battles = None
                    if isinstance(battles, list):
                        return ("fetched" if battles else "empty_log"), battles
                    outcome, retryable = "malformed_response", False
                elif status in (401, 403):
                    outcome, retryable = "authentication_failed", False
                elif status in (400, 404):
                    outcome, retryable = "bad_tag", False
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
            results.put(battles)


def _battle_logs(queue, client, max_workers):
    jobs, results = Queue(), Queue()
    workers = [
        Thread(target=_fetch_logs, args=(client, jobs, results), daemon=True)
        for _ in range(max_workers)
    ]
    for worker in workers:
        worker.start()
    try:
        # Keep breadth-first batch scheduling and reuse sessions across batches.
        while queue and client.remaining() != 0 and not client.authentication_failed.is_set():
            batch_size = min(max_workers, len(queue))
            for _ in range(batch_size):
                jobs.put(queue.popleft())
            for _ in range(batch_size):
                remaining = client.remaining()
                if remaining == 0 or client.authentication_failed.is_set():
                    return
                try:
                    battles = results.get(timeout=remaining)
                except Empty:
                    return
                if client.remaining() == 0 or client.authentication_failed.is_set():
                    return
                yield battles or ()
    finally:
        client.stop()
        for _ in workers:
            jobs.put(None)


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
    tags = [_player_tag(side.get("tag")) if isinstance(side, dict) else None
            for side in (opponent[0], team[0])]
    tag, opposing_tag = tags
    if not tag or not isinstance(battle_time, str) or not BATTLE_TIME.fullmatch(battle_time):
        raise ValueError("invalid observation identity")
    if not isinstance(team[0], dict) or tag == opposing_tag:
        raise ValueError("invalid opposing participant")
    timestamp = datetime.strptime(battle_time, "%Y%m%dT%H%M%S.%fZ").replace(tzinfo=timezone.utc)
    return tag, opposing_tag, f"{tag}_{battle_time}", timestamp.isoformat(
        timespec="milliseconds"
    ).replace("+00:00", "Z")


def extract_deck(battle):
    """Convert an API battle to the original training row format."""
    player = battle["opponent"][0]
    return legacy_deck(
        f"{_player_tag(player['tag'])}_{battle['battleTime']}",
        (battle.get("arena") or {}).get("name"),
        (battle.get("gameMode") or {}).get("name"),
        player["cards"], player.get("supportCards"),
    )


def crawl(seed, target, existing_ids=None, arena=None, max_workers=8,
          max_time=None, print_every=500, *, selection=None):
    selection = selection if selection is not None else population.Population(
        arenas=(arena,) if arena else (),
    )
    started = time.monotonic()
    deadline = None if max_time is None else started + max_time
    seen_ids = set(existing_ids or ())
    seed = _player_tag(seed)
    discovered = {seed} if seed else set()
    queue = deque(discovered)
    observations = []
    arenas = Counter()
    player_outcomes = Counter()
    rejected = Counter()
    selection_rejections = Counter()
    coverage = population.PopulationCoverage()
    duplicates = pending = 0
    request_count = retry_count = 0
    api_errors = {}
    next_progress = print_every
    status = "target_reached"
    snapshot = None
    catalogue = {"status": "not_checked", "snapshot_id": None}

    if deadline is not None and time.monotonic() >= deadline:
        status = "timeout"
    elif not seed:
        player_outcomes["bad_tag"] += 1
        status = "api_failure"
    elif target:
        try:
            key = get_api_key()
            if not key:
                raise RuntimeError("no API key")
            headers = {"Authorization": f"Bearer {key}"}
        except RuntimeError:
            api_errors["missing_credentials"] = 1
            status = "api_failure"
        else:
            client = BattleLogClient(deadline, headers)
            remaining = client.remaining()
            catalogue_timeout = 5 if remaining is None else min(5, remaining / 2)
            snapshot, catalogue = refresh_catalogue(headers, timeout=catalogue_timeout)
            if catalogue["status"] != "fresh":
                print(f"Warning: catalogue {catalogue['status']} ({catalogue['error']})",
                      file=sys.stderr)
            with closing(_battle_logs(queue, client, max_workers)) as logs:
                for battles in logs:
                    for battle in battles:
                        if client.remaining() == 0 or client.authentication_failed.is_set():
                            break
                        try:
                            identity = _identity(battle)
                            if identity is None:
                                rejected["battle_format"] += 1
                                continue
                            tag, opposing_tag, observation_id, battle_time = identity
                        except ValueError:
                            rejected["malformed_battle"] += 1
                            continue
                        if tag not in discovered:
                            discovered.add(tag)
                            queue.append(tag)
                        if observation_id in seen_ids:
                            duplicates += 1
                            continue
                        try:
                            observation = build_observation(
                                battle, observation_id, tag, opposing_tag, battle_time, utc_now()
                            )
                        except ValueError as error:
                            rejected[str(error)] += 1
                            continue
                        fields = population.BattleFields(observation)
                        reason = selection.rejection(fields)
                        if reason:
                            selection_rejections[reason] += 1
                            continue
                        if client.remaining() == 0 or client.authentication_failed.is_set():
                            break
                        seen_ids.add(observation_id)
                        observations.append(observation)
                        arenas[observation["arena"]["name"]] += 1
                        coverage.record(fields)
                        if len(observations) == target:
                            break
                    if len(observations) == target:
                        break
                    if print_every and len(observations) >= next_progress:
                        print(f"{len(observations):,}/{target:,} collected, {len(queue):,} queued",
                              file=sys.stderr, flush=True)
                        next_progress = (len(observations) // print_every + 1) * print_every

            player_outcomes = client.player_outcomes
            api_errors = dict(client.errors)
            request_count, retry_count = client.requests, client.retries
            pending = len(discovered) - len(queue) - sum(player_outcomes.values())
            if client.authentication_failed.is_set():
                status = "api_failure"
            elif len(observations) == target:
                status = "target_reached"
            elif client.remaining() == 0:
                status = "timeout"
            elif any(key not in {"fetched", "empty_log"} for key in player_outcomes):
                status = "api_failure"
            else:
                status = "exhausted"

    fetched = player_outcomes["fetched"] + player_outcomes["empty_log"]
    rejected.update(selection_rejections)
    stats = {
        "status": status,
        "accepted": len(observations),
        "elapsed_s": round(time.monotonic() - started, 3),
        "players_discovered": len(discovered),
        "players_fetched": fetched,
        "players_failed": sum(player_outcomes.values()) - fetched,
        "players_queued": len(queue),
        "players_pending": pending,
        "player_outcomes": dict(player_outcomes),
        "requests": request_count,
        "retries": retry_count,
        "api_errors": api_errors,
        "battles_skipped_dup": duplicates,
        "battles_rejected": sum(rejected.values()),
        "rejection_reasons": dict(rejected),
        "selection_rejections": dict(selection_rejections),
        "population_filters": selection.settings,
        "population_coverage": coverage.report(),
        "top_arenas": arenas.most_common(8),
        "source_schema": SOURCE_SCHEMA,
        "catalogue": catalogue,
    }
    return observations, stats, snapshot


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
    ap.add_argument("--seed", default=DEFAULT_SEED_TAG, help="starting player tag")
    population.add_arguments(ap)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--extend", action="store_true",
                      help="add observations to --out, skipping IDs already in it")
    mode.add_argument("--replace", action="store_true", help="allow replacing an existing --out")
    ap.add_argument("--workers", type=_positive_int, default=8)
    ap.add_argument("--max-time", type=_duration, default=None, help="wall-clock crawl cap (s)")
    ap.add_argument("--dedupe", action="store_true", help="collapse identical decks before saving")


def main():
    ap = argparse.ArgumentParser(description="BFS crawl the Clash Royale API for opponent decks")
    add_arguments(ap)
    return run(ap.parse_args())


def run(args):
    try:
        selection = population.Population.from_args(args)
    except (ValueError, OverflowError) as error:
        print(json.dumps({"status": "invalid_filters", "error": str(error), "saved": 0}))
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
    run_meta = {"seed": args.seed, "arena": arena, "target": args.target,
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
