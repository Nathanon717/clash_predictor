"""Exercise the public research CLI in an empty, disposable working directory."""

import gzip
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

ENTRY = Path(__file__).resolve().with_name("exp.py")
CARDS = ("Knight", "Zap", "Fireball", "Skeletons", "Ice Spirit", "Hog Rider",
         "The Log", "Archers", "Arrows", "Balloon", "Giant", "Cannon")


def run_cli(directory: Path, *args: str) -> str:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env.pop("CR_API_KEY", None)
    result = subprocess.run([sys.executable, str(ENTRY), *args], cwd=directory, env=env,
                            capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise RuntimeError(f"exp.py {' '.join(args)} exited {result.returncode}\n"
                           f"{result.stdout}{result.stderr}")
    return result.stdout


def check(directory: Path) -> None:
    rng = random.Random(42)
    data = directory / "data" / "datasets" / "sample.json.gz"
    data.parent.mkdir(parents=True)
    with gzip.open(data, "wt", encoding="utf-8") as stream:
        for i in range(40):
            deck = dict(id=f"sample-{i}", cards=rng.sample(CARDS, 8), tower_troop="Tower Princess")
            print(json.dumps(deck), file=stream)

    dataset = ("--dataset", data.name)
    model = "models/demo.pt"
    run_cli(directory, "split", *dataset, "--benchmark-out", "fixed.json",
            "--train-out", "train.json.gz")
    run_cli(directory, "run", *dataset, "--device", "cpu", "--max-iter", "1",
            "--embed", "8", "--hidden", "16", "--save", "demo.pt")
    row, = json.loads(run_cli(directory, "list", "--json"))
    run_cli(directory, "show", row["id"], "--verify")
    evaluation = json.loads(run_cli(directory, "eval", *dataset, "--model", model,
                                    "--partition", "validation", "--json"))
    run_cli(directory, "benchmark", *dataset, "--manifest", "fixed.json",
            "--model", "demo", model, "--out", "report.json")
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    net = next(item for item in report["results"] if item["method"] == "demo")
    metrics = evaluation["metrics"]
    if (metrics["n_scored_decks"] != 4 or metrics["mean_recall"] != row["metrics"]["mean_recall"]
            or not math.isclose(metrics["mean_recall"], net["mean_recall"])):
        raise RuntimeError("Training, checkpoint evaluation and benchmark disagree on validation")
    for route in (("--model", model), ("--dataset", "train.json.gz", "--model", "none")):
        prediction = json.loads(run_cli(directory, "predict", "--seen", "Knight", "--tower",
                                        "Tower Princess", *route, "--json"))
        if not prediction["scores"] or any(card == "Knight" for card, _ in prediction["scores"]):
            raise RuntimeError(f"Invalid prediction from {route}")


def main() -> int:
    try:
        with tempfile.TemporaryDirectory(prefix="deck-smoke-") as directory:
            check(Path(directory))
    except (OSError, RuntimeError, subprocess.TimeoutExpired, ValueError, KeyError) as error:
        print(f"Offline check failed. Check python -m pip install -r requirements.txt\n{error}",
              file=sys.stderr)
        return 1
    print("Offline CPU check passed on synthetic decks. Temporary research files removed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
