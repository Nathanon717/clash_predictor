"""Versioned Clash Royale card catalogue, independent of model token indices."""

import hashlib
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Queue
from threading import Thread

import requests

from clash_predictor.config import API_BASE, DATA_DIR
from clash_predictor.vocab import PINNED_MAPPING, vocab_hash


CATALOGUE_DIR = Path(DATA_DIR) / "raw" / "catalogue"
ROLES = {"cards": "items", "towers": "supportItems"}
SCHEMA_VERSION = 1


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def valid_id(value):
    return type(value) is int and value > 0


def _encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_snapshot(snapshot_id):
    """Read and verify a previously saved snapshot without network access."""
    if len(snapshot_id) != 64 or any(c not in "0123456789abcdef" for c in snapshot_id):
        raise ValueError("expected a full catalogue snapshot ID")
    snapshot = _read(CATALOGUE_DIR / "snapshots" / f"{snapshot_id}.json")
    content = {field: snapshot[field] for field in ("schema_version", "entries")}
    if (content["schema_version"] != SCHEMA_VERSION
            or snapshot["snapshot_id"] != snapshot_id
            or hashlib.sha256(_encoded(content)).hexdigest() != snapshot_id):
        raise ValueError("catalogue snapshot does not match its ID")
    return snapshot


def _write(path, value, *, replace=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        temp_path.write_bytes(_encoded(value) + b"\n")
        if replace:
            temp_path.replace(path)
        else:
            os.link(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def _pin_vocabulary(directory):
    path = directory / "vocabularies" / f"{vocab_hash}.json"
    if not path.exists():
        try:
            _write(path, {
                **PINNED_MAPPING,
                "variant_policy": "positive evolutionLevel maps to Evo",
            }, replace=False)
        except FileExistsError:
            pass


def _fetch(headers, deadline):
    timeout = deadline - time.monotonic()
    if timeout <= 0:
        raise requests.Timeout
    result = Queue()

    def request():
        try:
            response = requests.get(f"{API_BASE}/cards", headers=headers, timeout=timeout)
            response.raise_for_status()
            payload = response.json()
        except (ValueError, RecursionError):
            result.put((None, ValueError("malformed catalogue JSON")))
        except requests.RequestException as error:
            result.put((None, error))
        else:
            result.put((payload, None))

    # A requests timeout limits socket operations. Bound the total startup wait too.
    Thread(target=request, daemon=True).start()
    try:
        payload, error = result.get(timeout=max(0, deadline - time.monotonic()))
    except Empty as exc:
        raise requests.Timeout from exc
    if error is not None:
        raise error
    if not isinstance(payload, dict):
        raise ValueError("invalid catalogue")
    entries = {}
    for role, field in ROLES.items():
        rows = payload.get(field)
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"missing or empty {field}")
        entries[role] = {}
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"invalid {field} entry")
            identity, name = row.get("id"), row.get("name")
            max_evolution = row.get("maxEvolutionLevel", 0)
            if (not valid_id(identity) or str(identity) in entries[role]
                    or not isinstance(name, str) or not name.strip()
                    or type(max_evolution) is not int or max_evolution < 0):
                raise ValueError(f"invalid or duplicate {field} entry")
            entries[role][str(identity)] = row
    return entries


def _differences(old, new):
    differences = {}
    for role in ROLES:
        before, after = old.get(role, {}), new[role]
        added, missing = after.keys() - before.keys(), before.keys() - after.keys()
        renamed, changed = {}, []
        for key in sorted(before.keys() & after.keys()):
            if before[key]["name"] != after[key]["name"]:
                renamed[key] = {"from": before[key]["name"], "to": after[key]["name"]}
            if before[key] != after[key]:
                changed.append(key)
        differences[role] = {"added": sorted(added), "missing": sorted(missing),
                             "renamed": renamed, "changed": changed}
    return differences


def _first_seen(directory, entries, checked_at):
    seen = {role: dict.fromkeys(entries[role], checked_at) for role in ROLES}
    for path in (directory / "snapshots").glob("*.json"):
        snapshot = _read(path)
        for role, dates in seen.items():
            earlier = snapshot["first_seen"][role]
            for key in dates.keys() & earlier.keys():
                dates[key] = min(dates[key], earlier[key])
    return seen


def refresh_catalogue(headers, *, timeout=5, directory=None):
    """Return the usable snapshot and refresh report, falling back on failure."""
    directory = CATALOGUE_DIR if directory is None else Path(directory)
    current_path = directory / "current.json"
    deadline = time.monotonic() + timeout
    current, snapshot = {}, None
    error = "cache_error"
    try:
        if current_path.exists():
            current = _read(current_path)
            snapshot = _read(directory / "snapshots" / f'{current["snapshot_id"]}.json')
        _pin_vocabulary(directory)
        error = "invalid_response"
        entries = _fetch(headers, deadline)
        before = snapshot["entries"] if snapshot else {}
        changes = _differences(before, entries)
        for role, change in changes.items():
            if len(change["missing"]) > len(before.get(role, {})) / 2:
                raise ValueError("large catalogue truncation")
        if any(change["missing"] for change in changes.values()):
            # Confirm removals with a second complete response.
            if _fetch(headers, deadline) != entries:
                raise ValueError("inconsistent catalogue removals")
        content = {"schema_version": SCHEMA_VERSION, "entries": entries}
        snapshot_id = hashlib.sha256(_encoded(content)).hexdigest()
        checked_at = utc_now()
        path = directory / "snapshots" / f"{snapshot_id}.json"
        error = "cache_error"
        if path.exists():
            refreshed = _read(path)
        else:
            refreshed = {**content, "snapshot_id": snapshot_id,
                         "first_seen": _first_seen(directory, entries, checked_at)}
            try:
                _write(path, refreshed, replace=False)
            except FileExistsError:
                refreshed = _read(path)
        _write(current_path, {"snapshot_id": snapshot_id, "checked_at": checked_at})
    except requests.RequestException:
        error = "request_failed"
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        pass
    else:
        return refreshed, {
            "status": "fresh", "snapshot_id": snapshot_id, "checked_at": checked_at,
            "changes": changes,
        }
    return snapshot, {
        "status": "stale" if snapshot else "unavailable",
        "snapshot_id": snapshot["snapshot_id"] if snapshot else None,
        "checked_at": current.get("checked_at") if snapshot else None,
        "error": error,
    }
