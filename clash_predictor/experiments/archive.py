"""Read-only evidence index. Preserve original metric names and units."""

import csv
import json
from pathlib import Path

from . import registry, training


def evidence(root, notebook):
    if notebook.is_file():
        for number, line in enumerate(notebook.read_text(encoding="utf-8").splitlines(), 1):
            if line.startswith("### #"):
                yield dict(kind="notebook", source=str(notebook), line=number, label=line[4:])
    for journal in training.result_logs():
        for row in registry.read(journal):
            if "schema_version" not in row:
                yield dict(kind="legacy", source=str(journal), label=row["id"], data=row)
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix not in (".csv", ".log") and path.name not in (
                "Accuracy.txt", "experiments.json", "wandb-summary.json"):
            continue
        source = dict(source=str(path), sha256=registry.checksum(path))
        if path.suffix == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as stream:
                for i, row in enumerate(csv.DictReader(stream), 1):
                    yield dict(source, kind="csv", row=i, label=row.get("label"), data=row)
        elif path.name == "experiments.json":
            for group in json.loads(path.read_text(encoding="utf-8")):
                for i, row in enumerate(group["runs"], 1):
                    yield dict(source, kind="web", group=group["id"], row=i, label=row.get("label"),
                               data={k: v for k, v in row.items() if not k.endswith("_history")})
        elif path.name == "wandb-summary.json":
            yield dict(source, kind="wandb", label=path.parent.parent.name,
                       data=json.loads(path.read_text(encoding="utf-8")))
        elif path.suffix == ".log" or path.name == "Accuracy.txt":
            yield dict(source, kind="notes", label=path.name)


def history(args):
    for item in evidence(Path("experiments/historical"), Path("docs/research.md")):
        if args.kind and args.kind != item["kind"]:
            continue
        raw = json.dumps(item, ensure_ascii=False, allow_nan=False)
        if args.search and args.search.casefold() not in raw.casefold():
            continue
        if args.json:
            print(raw)
        else:
            location = item.get("line", item.get("row", ""))
            print(f"{item['kind']:9} {item['source']} {item.get('group', '')} {location} {item['label']}")
