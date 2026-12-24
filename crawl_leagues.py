"""Crawl Ranked decks league by league in equal batches, round after round.

    python crawl_leagues.py run       crawl until stopped (rerun it to continue)
    python crawl_leagues.py status    per-league totals and the league being crawled
    python crawl_leagues.py stop      finish the current round, then exit

Each league has a series of named crawls in the shared battle store. A round
brings every league up to the next multiple of ``--batch`` decks, league 1 first.
Each crawl targets the decks still missing. A league that runs dry
gives way to the next and is retried until it reaches the round's goal.
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from clash_predictor.data.battle_store import STORE_PATH, BattleStore

ROOT = Path(__file__).resolve().parent
STORE = ROOT / STORE_PATH
STATE = STORE.parent / ".league-crawls"
RETRY_API_S = 60
STALL_S = 600


def league_total(prefix, league):
    """Count the driver's imported and new crawls for one league."""
    stem = f"{prefix}_L{league}_"
    if not STORE.exists():
        return 0, None, f"{stem}1"
    with BattleStore(STORE, readonly=True) as store:
        rows = store._db.execute(
            """SELECT name, finished_at, new_decks, sightings,
                      json_type(settings, '$.legacy_sources')
               FROM crawls WHERE substr(name, 1, ?) = ? ORDER BY crawl_id""",
            (len(stem), stem),
        ).fetchall()
    total, unfinished, serial = 0, None, 0
    for name, finished, new_decks, sightings, legacy in rows:
        suffix = name[len(stem):]
        if not suffix.isascii() or not suffix.isdecimal():
            continue
        serial = max(serial, int(suffix))
        total += sightings if legacy else new_decks
        if finished is None:
            unfinished = name
    return total, unfinished, f"{stem}{serial + 1}"


def round_goal(totals, batch):
    """The total every league is working toward in the current round."""
    return (min(totals) // batch + 1) * batch


def round_complete(totals, batch):
    return len(set(totals)) == 1 and totals[0] > 0 and totals[0] % batch == 0


class Driver:
    def __init__(self, args):
        self.args = args
        self.status_path = STATE / f"{args.prefix}_driver.json"
        self.stop_path = STATE / f"{args.prefix}_stop"

    def write_status(self, **fields):
        STATE.mkdir(parents=True, exist_ok=True)
        fields["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        tmp = self.status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(fields), encoding="utf-8")
        tmp.replace(self.status_path)

    def collect(self, league, goal):
        total, _, name = league_total(self.args.prefix, league)
        command = ["--name", name, "--target", str(goal - total), "--mode", "ranked",
                   "--league", str(league), "--max-battle-age", str(self.args.max_age)]
        command = [sys.executable, str(Path(__file__).resolve()), "_collect", *command]
        print(f"\n== league {league}: {total:,}/{goal:,} -> {' '.join(command[3:])}", flush=True)
        self.write_status(state="crawling", league=league, goal=goal)
        process = subprocess.Popen(command, cwd=ROOT)
        try:
            return process.wait()
        except KeyboardInterrupt:
            process.wait()
            raise

    def run(self):
        leagues = self.args.leagues
        while True:
            totals = [league_total(self.args.prefix, league)[0] for league in leagues]
            if round_complete(totals, self.args.batch) and self.stop_path.exists():
                self.stop_path.unlink()
                print(f"Round complete at {totals[0]:,} decks per league; stopped as requested.")
                return 0
            goal = round_goal(totals, self.args.batch)
            before = sum(totals)
            for league in leagues:
                while league_total(self.args.prefix, league)[0] < goal:
                    code = self.collect(league, goal)
                    if code == 2:
                        print(f"API failure; retrying league {league} in {RETRY_API_S}s", flush=True)
                        self.write_status(state="api_retry", league=league, goal=goal)
                        time.sleep(RETRY_API_S)
                    elif code == 1:
                        print(f"League {league} ran dry; moving on and retrying it later", flush=True)
                        break
                    elif code != 0:
                        print(f"collect.py exited with {code}; stopping", file=sys.stderr)
                        return code
            if sum(league_total(self.args.prefix, league)[0] for league in leagues) == before:
                print(f"No league gained decks this pass; waiting {STALL_S}s", flush=True)
                self.write_status(state="waiting", league=None, goal=goal)
                time.sleep(STALL_S)


def status(args):
    driver = Driver(args)
    saved = json.loads(driver.status_path.read_text()) if driver.status_path.exists() else {}
    rows = [(league, *league_total(args.prefix, league)[:2]) for league in args.leagues]
    totals = [total for _, total, _ in rows]
    goal = round_goal(totals, args.batch)
    for league, total, _ in rows:
        marker = " <- crawling" if saved.get("state") == "crawling" and saved.get("league") == league else ""
        print(f"league {league}: {total:>11,}{marker}")
    print(f"total:    {sum(totals):>11,}")
    print(f"round {goal // args.batch}: goal {goal:,} per league")
    print(f"driver: {saved.get('state', 'never run')} (updated {saved.get('updated', '-')})")
    if driver.stop_path.exists():
        print("stop requested: the crawl ends when this round completes")


def stop(args):
    driver = Driver(args)
    if args.cancel:
        driver.stop_path.unlink(missing_ok=True)
        print("Stop request cancelled; the crawl continues indefinitely.")
        return
    STATE.mkdir(parents=True, exist_ok=True)
    driver.stop_path.touch()
    print("Stop requested: the crawl ends when every league reaches this round's goal.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", default="leagues", help="crawl name prefix (default: leagues)")
    ap.add_argument("--leagues", type=int, nargs="+", default=list(range(1, 8)))
    ap.add_argument("--batch", type=int, default=100_000, help="decks per league per round")
    sub = ap.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="crawl round after round until stopped")
    run_parser.add_argument("--max-age", type=int, default=2, help="--max-battle-age in days (default: 2)")
    status_parser = sub.add_parser("status", help="print per-league totals")
    status_parser.add_argument("--watch", type=float, metavar="SECONDS", help="repeat every SECONDS")
    stop_parser = sub.add_parser("stop", help="end the crawl when the current round completes")
    stop_parser.add_argument("--cancel", action="store_true", help="withdraw a stop request")
    args = ap.parse_args()
    if args.command == "status":
        while True:
            status(args)
            if not args.watch:
                return 0
            time.sleep(args.watch)
            print()
    if args.command == "stop":
        return stop(args) or 0
    driver = Driver(args)
    try:
        return driver.run()
    except KeyboardInterrupt:
        print("\nInterrupted; rerun `python crawl_leagues.py run` to continue.", file=sys.stderr)
        return 130
    finally:
        driver.write_status(state="stopped", league=None)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_collect"]:
        from clash_predictor.data import collection

        parser = argparse.ArgumentParser(allow_abbrev=False)
        collection.add_arguments(parser)
        raise SystemExit(collection.run(parser.parse_args(sys.argv[2:]), discard_empty=True))
    raise SystemExit(main())
