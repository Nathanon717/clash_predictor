"""CLI operations over the run journal and validation sweeps."""

import itertools
import json
import math
import statistics
import sys
import uuid

from clash_predictor.data.splitting import Corpus
from clash_predictor.vocab import mapping_digest, vocabulary_from_metadata
from . import registry, training


def find(identifier):
    rows = training.read_results("all")
    matches = [r for r in rows if r["id"].startswith(identifier)]
    exact = [r for r in matches if r["id"] == identifier]
    if exact:
        return exact[0]
    if len(matches) != 1:
        raise ValueError(f"unknown or ambiguous run ID: {identifier}")
    return matches[0]


def show(args):
    record = find(args.id)
    if args.verify:
        registry.verify_artifact(record)
        print("Checkpoint SHA-256 verified", file=sys.stderr)
    print(json.dumps(record, indent=2))


def runtime(environment):
    return {k: v for k, v in environment.items() if k not in ("git_head", "dirty")}


def replay(args):
    row = find(args.id)
    if row.get("schema_version") != 2 or row["status"] != "completed":
        raise ValueError("replay requires a completed version 2 run")
    config = row["config"]
    if mapping_digest(config) != row["config_sha256"]:
        raise ValueError("configuration digest differs")
    environment = registry.provenance()
    if runtime(environment) != runtime(row["environment"]):
        raise ValueError("source or runtime differs from original run")
    corpus = Corpus.read(args.dataset or config["dataset"])
    vocabulary = vocabulary_from_metadata(row)
    p = dict(config, dataset=args.dataset or config["dataset"], vocabulary=vocabulary,
             save=args.save, tag=args.tag or row["tag"])
    cache = {}
    if (corpus.sha256 != row["rows_sha256"]
            or training.projected_vocabulary(corpus, vocabulary).export() != row["mapping"]
            or training.partition(corpus, p, cache)[1] != row["partition"]):
        raise ValueError("dataset, vocabulary or partition differs from original run")
    result = training.do_run(corpus, p, environment=environment, replay_of=row["id"], cache=cache)
    if result["metrics"] != row["metrics"]:
        print("Replay metrics differ from original run", file=sys.stderr)
        return 1
    print("Replay metrics match exactly")


def sweep(corpus, vocabulary, base, axes, args):
    for key, values in axes.items():
        if len(set(values)) != len(values):
            raise ValueError(f"duplicate sweep value for {key}")
    count = math.prod(map(len, axes.values()))
    if args.max_runs is not None and count > args.max_runs:
        raise ValueError(f"{count} runs exceeds --max-runs {args.max_runs}")
    sid = args.resume_sweep or uuid.uuid4().hex
    environment = registry.provenance()
    mapping = training.projected_vocabulary(corpus, vocabulary).metadata()["mapping_sha256"]
    plan = mapping_digest([base, axes, corpus.sha256, corpus.meta, mapping, runtime(environment)])
    done = {}
    if args.resume_sweep:
        previous = [r for r in training.read_results("all") if (r.get("sweep") or {}).get("id") == sid]
        if not previous or any(r["sweep"]["plan_sha256"] != plan for r in previous):
            raise ValueError("unknown sweep or changed configuration, dataset, mapping, source or runtime")
        for r in previous:
            if r["status"] == "completed":
                if r["save"]:
                    registry.verify_artifact(r)
                done[r["sweep"]["index"]] = r

    def grid():
        for i, combo in enumerate(itertools.product(*axes.values()), 1):
            p = {**base, **dict(zip(axes, combo)), "vocabulary": vocabulary}
            if p["save"]:
                p["save"] = p["save"].replace("{seed}", str(p["seed"])).replace("{index}", str(i))
                if "{" in p["save"] or "}" in p["save"]:
                    raise ValueError("unknown --save template field")
            yield i, p

    # Check every combination before spending time on the first fit.
    targets = set()
    cache = {}
    for i, p in grid():
        training.validate(p)
        if args.dry_run:
            training.partition(corpus, p, cache)
        if p["save"]:
            target = training.model_path(p["save"]).resolve()
            if target in targets:
                raise ValueError("use {seed} or {index} in --save for distinct sweep checkpoints")
            targets.add(target)
            if i not in done:
                training.check_output(p["save"])
    print(f"Sweep {sid}: {count} run(s), {len(done)} already complete", flush=True)
    for i, p in grid():
        if i in done:
            continue
        label = ", ".join(f"{k}={p[k]}" for k in axes if len(axes[k]) > 1) or "default"
        print(f"[{i}/{count}] {label}")
        if args.dry_run:
            print(json.dumps(training.configuration(p), sort_keys=True), p["save"])
            continue
        info = dict(id=sid, index=i, count=count, plan_sha256=plan, axes=axes, save_template=base["save"])
        try:
            done[i] = training.do_run(corpus, p, environment=environment, sweep=info, cache=cache)
        except Exception as error:
            print(f"  FAILED: {error}", file=sys.stderr)
            if args.fail_fast:
                break
    if not args.dry_run:
        summarize(done.values(), "mean_recall" if args.robustness else "top1")
        if len(done) != count:
            return 1


def summarize(rows, metric):
    """Rank configurations within protocol and identical seed panels only."""
    groups = {}
    labels = {}
    configurations = {}
    for row in rows:
        protocol = registry.protocol(row)
        value = row["metrics"].get(metric)
        if not protocol or value is None:
            print(f"{row['id']}: no verified {metric} comparison")
            continue
        base = row["evo_mode"] == "ignore" or row["mapping"].get("variant_policy") == "base"
        labels[protocol] = "base" if base else "exact"
        config = row["config"].copy()
        seed = config.pop("seed")
        key = (protocol, mapping_digest(config))
        configurations[key] = config
        panel = groups.setdefault(key, {})
        if seed in panel:
            raise ValueError(f"duplicate training seed {seed} for configuration {key[1]}")
        steps = row["optimizer_steps"] + row.get("pretraining", {}).get("optimizer_steps", 0)
        panel[seed] = (value, row["id"], steps)
    panels = {}
    for (protocol, config), runs in groups.items():
        seeds = tuple(sorted(runs))
        values = [runs[s][0] for s in seeds]
        sd = statistics.stdev(values) if len(values) > 1 else None
        panels.setdefault((protocol, seeds), []).append(
            (statistics.mean(values), config, sd, [runs[s][1] for s in seeds], [runs[s][2] for s in seeds]))
    for (protocol, seeds), entries in panels.items():
        configs = [configurations[protocol, entry[1]] for entry in entries]
        varying = sorted(k for k in set().union(*configs)
                         if len({str(c.get(k)) for c in configs}) > 1)
        print(f"Ranked by {metric} ({labels[protocol]} targets) protocol={protocol[:12]} "
              f"seeds={seeds} (mean, sample SD, total updates per seed, run IDs)")
        for mean, config, sd, ids, steps in sorted(entries, reverse=metric not in ("ece", "brier")):
            spread = "n/a" if sd is None else f"{sd:.6f}"
            params = configurations[protocol, config]
            label = " ".join(f"{key}={params.get(key)}" for key in varying)
            print(f"  {config[:12]}  {mean:.6f}  {spread}  {steps}  {' '.join(ids)}  {label}")
