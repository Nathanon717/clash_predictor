"""Local run journal, content identity and descriptive comparison groups."""

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from clash_predictor.vocab import mapping_digest


def now():
    return datetime.now(timezone.utc).isoformat()


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def provenance():
    import numpy
    import torch

    root = Path(__file__).resolve().parents[2]
    files = [root / "exp.py", *(root / "clash_predictor").rglob("*.py")]
    sources = {p.relative_to(root).as_posix(): checksum(p) for p in files if p.is_file()}
    info = dict(source_sha256=mapping_digest(sources), python=platform.python_version(),
                platform=platform.platform(), numpy=numpy.__version__, torch=str(torch.__version__),
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                threads=torch.get_num_threads(), git_head=None, dirty=None)

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, stderr=subprocess.DEVNULL,
                                       timeout=5).decode().strip()

    try:
        info["git_head"] = git("rev-parse", "HEAD")
        info["dirty"] = bool(git("status", "--porcelain", "--", "exp.py", "clash_predictor"))
    except (OSError, subprocess.SubprocessError, UnicodeError):
        pass
    return info


@contextmanager
def _writer(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            # Reserve one byte beyond the journal. Closing releases the lock.
            stream.seek(1 << 40)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX)
        yield stream


def append(path, record):
    if record.get("schema_version") == 2:
        record = dict(record, record_sha256=mapping_digest(record))
    raw = json.dumps(record, allow_nan=False, separators=(",", ":")).encode("ascii")
    with _writer(Path(path)) as stream:
        if stream.seek(0, os.SEEK_END):
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b"\n":
                raw = b"\n" + raw  # isolate a torn last record
        stream.write(raw + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def read(path, status="completed"):
    """Fold start/terminal events. Retain the original completed-only API."""
    path = Path(path)
    if not path.exists():
        return []
    runs = {}
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
                    raise ValueError("missing run ID")
                if row.get("schema_version") == 2:
                    digest = row.pop("record_sha256", None)
                    if digest != mapping_digest(row):
                        raise ValueError("record digest differs")
                if row.get("sweep") is not None and not isinstance(row["sweep"], dict):
                    raise ValueError("invalid sweep")
                state = row.setdefault("status", "completed")
                if state not in ("started", "completed", "interrupted", "failed"):
                    raise ValueError("invalid run status")
                if not all(isinstance(row.get(k), str) for k in ("backend", "dataset")):
                    raise ValueError("missing backend or dataset")
                if state == "completed":
                    metrics = row.get("metrics")
                    if not isinstance(metrics, dict) or not isinstance(row.get("params", {}), dict):
                        raise ValueError("invalid metrics or parameters")
                    for key in ("top1", "top3", "top5", "mean_recall", "ece", "brier"):
                        value = metrics.get(key)
                        if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                            raise ValueError(f"invalid {key}")
                previous = runs.get(row["id"])
                if previous and (previous["status"] != "started" or state == "started"):
                    raise ValueError(f"duplicate run ID {row['id']}")
                runs[row["id"]] = row
            except (ValueError, OverflowError) as error:
                print(f"{path}:{number}: skipped record: {error}", file=sys.stderr)
    return [r for r in runs.values() if status == "all" or r["status"] == status]


def protocol(row):
    """Require aligned populations, target semantics, masks and implementation."""
    if row.get("schema_version") != 2 or row.get("status") != "completed":
        return None
    try:
        part, metrics = row["partition"], row["metrics"]
        settings = {**part["settings"], "evo_mode": row["evo_mode"] == "ignore"}
        fields = [part["rows_sha256"], part["version"], settings, row["evaluated"],
                  *(part[k]["ordinal_sha256"] for k in ("train", "validation", "test")),
                  row["mapping_sha256"], row["task_version"], metrics["evaluation_version"],
                  metrics["n_input_decks"], metrics["n_scored_decks"], row["environment"]["source_sha256"]]
        if "mean_recall" in metrics:
            fields.extend([metrics["eval_mask_seed"], metrics["n_contexts_per_reveal"]])
        if (None not in fields and 0 < metrics["n_scored_decks"] <= metrics["n_input_decks"]
                and metrics["n_input_decks"] == part[row["evaluated"]]["rows"]):
            return mapping_digest(fields)
    except (KeyError, TypeError):
        pass
    return None


def verify_artifact(row):
    if not row.get("model_file") or not row.get("model_sha256"):
        raise ValueError(f"{row['id']} has no verifiable checkpoint")
    path = Path(row["model_file"])
    if checksum(path) != row["model_sha256"]:
        raise ValueError(f"checkpoint digest differs: {path}")
    return path
